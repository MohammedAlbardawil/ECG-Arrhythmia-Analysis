"""Beat-by-beat comparison of detected R peaks against reference annotations.

Follows the ANSI/AAMI EC57 convention: a detection matches a reference beat if
it falls within 150 ms of it, with each reference matched at most once.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

AAMI_MATCH_TOLERANCE_S = 0.150


@dataclass(frozen=True)
class DetectionMetrics:
    """Detection counts and summary statistics.

    Attributes
    ----------
    sensitivity:
        TP / (TP + FN): fraction of reference beats that were detected.
    positive_predictivity:
        TP / (TP + FP): fraction of detections that are real beats.
    mean_abs_error_ms:
        Mean absolute timing error of matched detections.
    """

    tp: int
    fp: int
    fn: int
    mean_abs_error_ms: float

    @property
    def sensitivity(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def positive_predictivity(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def f1(self) -> float:
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denom if denom else float("nan")

    @property
    def error_rate(self) -> float:
        """(FP + FN) / number of reference beats, as reported by Pan & Tompkins."""
        n_ref = self.tp + self.fn
        return (self.fp + self.fn) / n_ref if n_ref else float("nan")

    def to_dict(self) -> dict[str, float]:
        return {
            **asdict(self),
            "sensitivity": self.sensitivity,
            "positive_predictivity": self.positive_predictivity,
            "f1": self.f1,
            "error_rate": self.error_rate,
        }

    def __add__(self, other: DetectionMetrics) -> DetectionMetrics:
        """Pool counts across records (gross statistics)."""
        tp = self.tp + other.tp
        weighted_error = self.mean_abs_error_ms * self.tp + other.mean_abs_error_ms * other.tp
        return DetectionMetrics(
            tp=tp,
            fp=self.fp + other.fp,
            fn=self.fn + other.fn,
            mean_abs_error_ms=weighted_error / tp if tp else float("nan"),
        )


def match_beats(
    reference: np.ndarray, detected: np.ndarray, tolerance: int
) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching of detections to reference beats.

    Candidate pairs within ``tolerance`` samples are matched closest-first,
    so each detection and each reference beat is used at most once.

    Returns
    -------
    (ref_idx, det_idx):
        Index arrays into ``reference`` and ``detected`` for matched pairs.
    """
    reference = np.sort(np.asarray(reference, dtype=np.int64))
    detected = np.sort(np.asarray(detected, dtype=np.int64))
    if len(reference) == 0 or len(detected) == 0:
        empty = np.array([], dtype=np.int64)
        return empty, empty

    # Candidate pairs: for each detection, the reference beats within tolerance.
    lo = np.searchsorted(reference, detected - tolerance, side="left")
    hi = np.searchsorted(reference, detected + tolerance, side="right")
    det_idx = np.repeat(np.arange(len(detected)), hi - lo)
    ref_idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)]).astype(
        np.int64
    )
    if len(ref_idx) == 0:
        empty = np.array([], dtype=np.int64)
        return empty, empty

    order = np.argsort(np.abs(detected[det_idx] - reference[ref_idx]), kind="stable")
    ref_used = np.zeros(len(reference), dtype=bool)
    det_used = np.zeros(len(detected), dtype=bool)
    pairs: list[tuple[int, int]] = []
    for k in order:
        r, d = ref_idx[k], det_idx[k]
        if not ref_used[r] and not det_used[d]:
            ref_used[r] = det_used[d] = True
            pairs.append((r, d))
    pairs.sort()
    matched = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    return matched[:, 0], matched[:, 1]


def _outside(samples: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    """Boolean mask of samples not inside any ``[start, end)`` interval."""
    mask = np.ones(len(samples), dtype=bool)
    for start, end in np.asarray(intervals, dtype=np.int64).reshape(-1, 2):
        mask &= ~((samples >= start) & (samples < end))
    return mask


def evaluate_detection(
    reference: np.ndarray,
    detected: np.ndarray,
    fs: float,
    tolerance_s: float = AAMI_MATCH_TOLERANCE_S,
    exclude_intervals: np.ndarray | None = None,
) -> DetectionMetrics:
    """Score detected R peaks against reference beat locations.

    Parameters
    ----------
    exclude_intervals:
        Optional ``(n, 2)`` array of ``[start, end)`` sample ranges in which
        neither reference beats nor detections are counted, e.g. ventricular
        flutter episodes (``ECGRecord.vf_intervals``), as AAMI EC57 specifies.
    """
    reference = np.sort(np.asarray(reference, dtype=np.int64))
    detected = np.sort(np.asarray(detected, dtype=np.int64))
    if exclude_intervals is not None and len(exclude_intervals):
        reference = reference[_outside(reference, exclude_intervals)]
        detected = detected[_outside(detected, exclude_intervals)]
    ref_idx, det_idx = match_beats(reference, detected, int(round(tolerance_s * fs)))
    tp = len(ref_idx)
    errors_ms = np.abs(detected[det_idx] - reference[ref_idx]) / fs * 1000
    return DetectionMetrics(
        tp=tp,
        fp=len(detected) - tp,
        fn=len(reference) - tp,
        mean_abs_error_ms=float(errors_ms.mean()) if tp else float("nan"),
    )
