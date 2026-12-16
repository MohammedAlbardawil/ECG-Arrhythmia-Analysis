from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ecg_analysis.classification import CLASSES, design_matrix, make_model
from ecg_analysis.data import load_record
from ecg_analysis.features import record_features
from ecg_analysis.pipeline import ModelBundle, analyze_record

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def record_and_bundle(local_record, tmp_path):
    """The synthetic WFDB record plus a tiny model trained on its own features.

    The model is only there to exercise the plumbing; its accuracy is irrelevant.
    """
    data_dir, _, r_peaks = local_record
    rec = load_record("999", data_dir=data_dir, download=False)
    table = record_features(rec)
    table["label"] = [CLASSES[i % len(CLASSES)] for i in range(len(table))]
    X = design_matrix(table, "reference_relative")
    model = make_model("logreg").fit(X, table["label"])
    path = tmp_path / "model.joblib"
    joblib.dump(
        {"model": model, "feature_set": "reference_relative", "columns": list(X.columns)}, path
    )
    return rec, ModelBundle.load(path), r_peaks


@pytest.mark.parametrize("source", ["detected", "annotated"])
def test_analyze_record(record_and_bundle, source):
    rec, bundle, r_peaks = record_and_bundle
    result = analyze_record(rec, bundle, source)
    beats = result.beats

    assert len(beats) == len(r_peaks) - 2  # first and last beat lack a neighbour
    assert set(beats["predicted"]) <= set(CLASSES)
    proba = beats[[f"p_{c}" for c in CLASSES]].to_numpy()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_allclose(beats["confidence"], proba.max(axis=1))
    np.testing.assert_allclose(beats["heart_rate_bpm"], 72.0, rtol=0.02)

    labels = dict(zip(beats["sample"], beats["true_label"], strict=True))
    tolerance = 2 if source == "detected" else 0
    v_beat = min(labels, key=lambda s: abs(s - r_peaks[3]))
    assert abs(v_beat - r_peaks[3]) <= tolerance
    assert labels[v_beat] == "V"

    report = result.classification_report()
    assert report is not None and report.n == len(beats)
    assert sum(result.predicted_counts().values()) == len(beats)
    if source == "detected":
        assert result.detection is not None and result.detection.sensitivity == 1.0
    else:
        assert result.detection is None
    assert len(result.missed_samples) == 0


def test_missed_beats_are_reported(record_and_bundle):
    rec, bundle, r_peaks = record_and_bundle
    # Flatten one complex so the detector cannot find it.
    signal = rec.signal.copy()
    signal[r_peaks[5] - 60 : r_peaks[5] + 60] = 0.0
    result = analyze_record(replace(rec, signal=signal), bundle, "detected")
    assert r_peaks[5] in result.missed_samples
    assert result.detection is not None and result.detection.fn >= 1


def test_unknown_beat_source(record_and_bundle):
    rec, bundle, _ = record_and_bundle
    with pytest.raises(ValueError):
        analyze_record(rec, bundle, "imagined")  # type: ignore[arg-type]


@pytest.mark.skipif(
    not (REPO_ROOT / "models" / "hgb_reference_relative.joblib").exists()
    or not (REPO_ROOT / "data" / "mitdb" / "233.dat").exists(),
    reason="needs the trained model and the MIT-BIH data (run the scripts first)",
)
def test_dashboard_renders(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(REPO_ROOT)
    app = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard.py"), default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Record 233"
    labels = [m.label for m in app.metric]
    assert "Label agreement" in labels

    app.button[1].click().run()  # "Next V beat"
    assert not app.exception
    assert app.session_state["start_s"] > 0


def _scored_analysis(beat_samples, beat_symbols, peaks, predicted, vf=()):
    from ecg_analysis.data import ECGRecord
    from ecg_analysis.pipeline import RecordAnalysis

    rec = ECGRecord(
        name="t",
        signal=np.zeros(10_000),
        fs=360.0,
        lead="MLII",
        beat_samples=np.asarray(beat_samples),
        beat_symbols=np.asarray(beat_symbols),
        vf_intervals=np.asarray(vf, dtype=np.int64).reshape(-1, 2),
        metadata={},
    )
    beats = pd.DataFrame({"sample": np.asarray(peaks), "predicted": np.asarray(predicted)})
    return RecordAnalysis(rec, rec.signal, "detected", beats, None, np.array([]))


def test_end_to_end_confusion_counts_detection_errors():
    from ecg_analysis.pipeline import end_to_end_confusion, end_to_end_metrics

    analysis = _scored_analysis(
        beat_samples=[1000, 2000, 3000, 4000, 6400],
        beat_symbols=["N", "A", "V", "Q", "V"],  # V at 3000 is missed; Q is not scored
        peaks=[1003, 2010, 4001, 5000, 6500],  # 5000 is an extra detection
        predicted=["N", "N", "N", "V", "V"],
        vf=[(6000, 7000)],  # beat and detection inside VF are ignored
    )
    confusion = end_to_end_confusion(analysis)
    assert confusion.loc["N", "N"] == 1
    assert confusion.loc["S", "N"] == 1
    assert confusion.loc["V", "missed"] == 1
    assert confusion.loc["none", "V"] == 1
    assert confusion.to_numpy().sum() == 4

    metrics = end_to_end_metrics(confusion)
    assert metrics.loc["N", "sensitivity"] == 1.0
    assert metrics.loc["N", "positive_predictivity"] == 0.5  # one of two N calls is an S beat
    assert metrics.loc["V", "sensitivity"] == 0.0  # the missed V counts against sensitivity
    assert metrics.loc["V", "positive_predictivity"] == 0.0  # the extra detection counts too
    assert metrics.loc["V", "missed"] == 1
