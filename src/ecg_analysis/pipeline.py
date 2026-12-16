"""End-to-end analysis of one record: preprocess, detect, extract features, classify, score.

This module holds the logic behind the dashboard, so it can be tested without a UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from ecg_analysis.classification import CLASSES, ClassificationReport, design_matrix
from ecg_analysis.config import MITBIH_TO_AAMI
from ecg_analysis.data import ECGRecord
from ecg_analysis.detection import pan_tompkins
from ecg_analysis.evaluation import (
    AAMI_MATCH_TOLERANCE_S,
    DetectionMetrics,
    evaluate_detection,
    match_beats,
)
from ecg_analysis.features import extract_features
from ecg_analysis.preprocessing import preprocess

BeatSource = Literal["detected", "annotated"]
DEFAULT_MODEL_PATH = Path("models/hgb_reference_relative.joblib")


@dataclass(frozen=True)
class ModelBundle:
    """A trained classifier with the feature set and column order it expects."""

    model: object
    feature_set: str
    columns: list[str]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> ModelBundle:
        saved = joblib.load(path)
        return cls(saved["model"], saved["feature_set"], list(saved["columns"]))

    def predict(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predicted class and class probabilities (columns in ``CLASSES`` order)."""
        X = design_matrix(table, self.feature_set)[self.columns]
        proba = pd.DataFrame(self.model.predict_proba(X), columns=self.model.classes_)
        proba = proba.reindex(columns=list(CLASSES), fill_value=0.0).to_numpy()
        return np.asarray(CLASSES)[proba.argmax(axis=1)], proba


@dataclass(frozen=True)
class RecordAnalysis:
    """Everything the dashboard shows for one record.

    ``beats`` has one row per classified beat: ``sample``, ``time_s``,
    ``predicted``, ``confidence``, one ``p_<class>`` column per class,
    ``true_label`` (AAMI class of the matched reference beat, or ``None`` for
    a detection with no reference beat) and ``heart_rate_bpm`` (from the
    previous RR interval).
    """

    record: ECGRecord
    clean_signal: np.ndarray
    beat_source: BeatSource
    beats: pd.DataFrame
    detection: DetectionMetrics | None
    missed_samples: np.ndarray  # reference beats with no detection (empty for "annotated")

    @property
    def labelled(self) -> pd.DataFrame:
        return self.beats[self.beats["true_label"].isin(CLASSES)]

    def classification_report(self) -> ClassificationReport | None:
        """Agreement with the reference labels, over beats with an N/S/V/F reference."""
        labelled = self.labelled
        if labelled.empty:
            return None
        return ClassificationReport.from_predictions(labelled["true_label"], labelled["predicted"])

    def predicted_counts(self) -> dict[str, int]:
        counts = self.beats["predicted"].value_counts()
        return {c: int(counts.get(c, 0)) for c in CLASSES}


def _reference_labels(rec: ECGRecord, peaks: np.ndarray) -> np.ndarray:
    """AAMI label of the reference beat matched to each peak, ``None`` if unmatched."""
    tolerance = int(round(AAMI_MATCH_TOLERANCE_S * rec.fs))
    ref_idx, peak_idx = match_beats(rec.beat_samples, peaks, tolerance)
    labels = np.full(len(peaks), None, dtype=object)
    labels[peak_idx] = [MITBIH_TO_AAMI[s] for s in rec.beat_symbols[ref_idx]]
    return labels


def analyze_record(
    rec: ECGRecord, bundle: ModelBundle, beat_source: BeatSource = "detected"
) -> RecordAnalysis:
    """Run the full pipeline on a record.

    Parameters
    ----------
    beat_source:
        ``"detected"`` classifies the Pan-Tompkins detections, as in real use.
        ``"annotated"`` classifies the reference beat positions, as in the
        published evaluation protocol.
    """
    clean = preprocess(rec.signal, rec.fs)
    detection = None
    missed = np.array([], dtype=np.int64)
    if beat_source == "detected":
        peaks = pan_tompkins(rec.signal, rec.fs).r_peaks
        detection = evaluate_detection(
            rec.beat_samples, peaks, rec.fs, exclude_intervals=rec.vf_intervals
        )
        tolerance = int(round(AAMI_MATCH_TOLERANCE_S * rec.fs))
        ref_idx, _ = match_beats(rec.beat_samples, peaks, tolerance)
        missed = np.delete(rec.beat_samples, ref_idx)
    elif beat_source == "annotated":
        peaks = rec.beat_samples
    else:
        raise ValueError(f"Unknown beat source {beat_source!r}")

    features, kept = extract_features(clean, peaks, rec.fs, already_preprocessed=True)
    kept_peaks = peaks[kept]
    table = features.assign(record=rec.name)
    predicted, proba = bundle.predict(table)

    previous_peaks = peaks[np.flatnonzero(kept) - 1]
    beats = pd.DataFrame(
        {
            "sample": kept_peaks,
            "time_s": kept_peaks / rec.fs,
            "predicted": predicted,
            "confidence": proba.max(axis=1),
            **{f"p_{c}": proba[:, i] for i, c in enumerate(CLASSES)},
            "true_label": _reference_labels(rec, kept_peaks),
            "heart_rate_bpm": 60.0 * rec.fs / (kept_peaks - previous_peaks),
        }
    )
    return RecordAnalysis(rec, clean, beat_source, beats, detection, missed)


MISSED, EXTRA = "missed", "none"


def end_to_end_confusion(analysis: RecordAnalysis) -> pd.DataFrame:
    """Confusion matrix of a whole run, counting detection errors as classification errors.

    Rows are the reference class (N/S/V/F) plus ``"none"`` for detections with no
    reference beat; columns are the predicted class plus ``"missed"`` for reference
    beats with no classified detection (missed by the detector, or too close to
    the record's edge for a feature window). Reference Q beats and everything
    inside ventricular flutter/fibrillation episodes are left out, as in the
    detection evaluation.
    """
    rec = analysis.record
    rows, cols = [*CLASSES, EXTRA], [*CLASSES, MISSED]
    confusion = pd.DataFrame(0, index=rows, columns=cols, dtype=np.int64)

    def outside_vf(samples: np.ndarray) -> np.ndarray:
        keep = np.ones(len(samples), dtype=bool)
        for start, end in rec.vf_intervals:
            keep &= (samples < start) | (samples > end)
        return keep

    ref_samples = rec.beat_samples
    ref_labels = np.array([MITBIH_TO_AAMI[s] for s in rec.beat_symbols], dtype=object)
    peaks = analysis.beats["sample"].to_numpy()
    predicted = analysis.beats["predicted"].to_numpy()

    tolerance = int(round(AAMI_MATCH_TOLERANCE_S * rec.fs))
    ref_idx, peak_idx = match_beats(ref_samples, peaks, tolerance)
    for r, p in zip(ref_idx, peak_idx, strict=True):
        if ref_labels[r] in CLASSES and outside_vf(ref_samples[[r]])[0]:
            confusion.loc[ref_labels[r], predicted[p]] += 1

    ref_unmatched = np.setdiff1d(np.arange(len(ref_samples)), ref_idx)
    ref_unmatched = ref_unmatched[outside_vf(ref_samples[ref_unmatched])]
    for label in ref_labels[ref_unmatched]:
        if label in CLASSES:
            confusion.loc[label, MISSED] += 1

    peak_unmatched = np.setdiff1d(np.arange(len(peaks)), peak_idx)
    peak_unmatched = peak_unmatched[outside_vf(peaks[peak_unmatched])]
    for label in predicted[peak_unmatched]:
        confusion.loc[EXTRA, label] += 1
    return confusion


def end_to_end_metrics(confusion: pd.DataFrame) -> pd.DataFrame:
    """Per-class sensitivity, positive predictivity and F1 from :func:`end_to_end_confusion`.

    Missed beats lower sensitivity; extra detections lower positive predictivity.
    """
    correct = np.diag(confusion.loc[list(CLASSES), list(CLASSES)]).astype(float)
    reference = confusion.loc[list(CLASSES)].sum(axis=1).to_numpy()
    predicted = confusion[list(CLASSES)].sum(axis=0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(reference > 0, correct / reference, np.nan)
        ppv = np.where(predicted > 0, correct / predicted, np.nan)
        f1 = np.where(se + ppv > 0, 2 * se * ppv / (se + ppv), 0.0)
    return pd.DataFrame(
        {
            "beats": reference.astype(int),
            "missed": confusion.loc[list(CLASSES), MISSED].to_numpy(),
            "sensitivity": se,
            "positive_predictivity": ppv,
            "f1": f1,
        },
        index=pd.Index(CLASSES, name="class"),
    )
