"""Heartbeat segmentation and feature extraction.

Each beat is described by four feature groups:

* **RR intervals** - timing relative to neighbouring beats and to the patient's
  recent rhythm. Supraventricular (S) and ventricular (V) ectopic beats are
  premature, and V beats are usually followed by a compensatory pause.
* **Morphology** - QRS width, amplitudes, areas and energy on the
  preprocessed ECG (millivolts).
* **Wavelet** - Daubechies-1 (Haar) level-4 approximation coefficients of the
  beat window: a compact, smoothed description of the waveform shape.
* **Template similarity** - correlation and RMS difference between each beat
  and the patient's median beat. Ectopic beats look different from the
  patient's dominant beat; comparing against the patient's own template
  adapts to inter-patient differences without using any labels.

RR features use only past beats (no look-ahead) except ``post_rr``, which by
definition needs the next beat. The template is the median of all beats in the
record; it is label-free, so it introduces no label leakage.

References
----------
- de Chazal P, O'Dwyer M, Reilly RB. IEEE Trans Biomed Eng 51(7):1196-1206, 2004.
- Mondejar-Guerra V, et al. "Heartbeat classification fusing temporal and
  morphological information of ECGs via ensemble of classifiers."
  Biomed Signal Process Control 47:41-48, 2019.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pywt
from scipy import stats

from ecg_analysis.config import MITBIH_TO_AAMI
from ecg_analysis.data import ECGRecord
from ecg_analysis.preprocessing import preprocess

META_COLUMNS = ("record", "sample", "symbol", "label")


@dataclass(frozen=True)
class BeatWindow:
    """Beat window around the R peak, in seconds."""

    pre_s: float = 0.25
    post_s: float = 0.40

    def samples(self, fs: float) -> tuple[int, int]:
        return int(round(self.pre_s * fs)), int(round(self.post_s * fs))


DEFAULT_WINDOW = BeatWindow()
WAVELET = "db1"
WAVELET_LEVEL = 4
LOCAL_RR_BEATS = 10
GLOBAL_RR_WINDOW_S = 300.0


def valid_beats(r_peaks: np.ndarray, n_samples: int, fs: float, window: BeatWindow) -> np.ndarray:
    """Mask of beats that can be fully described.

    A beat needs a previous and a next beat (for RR features) and a complete
    window inside the signal.
    """
    r_peaks = np.asarray(r_peaks, dtype=np.int64)
    pre, post = window.samples(fs)
    mask = (r_peaks - pre >= 0) & (r_peaks + post < n_samples)
    if len(mask):
        mask[0] = False
        mask[-1] = False
    return mask


def extract_beat_windows(
    signal: np.ndarray, r_peaks: np.ndarray, fs: float, window: BeatWindow = DEFAULT_WINDOW
) -> np.ndarray:
    """Stack fixed-length windows centred on each R peak: shape ``(n_beats, length)``.

    All peaks must have a complete window inside the signal (see :func:`valid_beats`).
    """
    pre, post = window.samples(fs)
    r_peaks = np.asarray(r_peaks, dtype=np.int64)
    if len(r_peaks) and (r_peaks.min() - pre < 0 or r_peaks.max() + post >= len(signal)):
        raise ValueError("Some beat windows extend past the signal boundaries")
    offsets = np.arange(-pre, post + 1)
    return np.asarray(signal)[r_peaks[:, None] + offsets[None, :]]


def _trailing_mean(values: np.ndarray, times: np.ndarray, span: float) -> np.ndarray:
    """Mean of ``values`` whose ``times`` fall in ``(t - span, t]`` for each t."""
    csum = np.concatenate([[0.0], np.cumsum(values)])
    hi = np.arange(1, len(values) + 1)
    lo = np.searchsorted(times, times - span, side="right")
    return (csum[hi] - csum[lo]) / (hi - lo)


def rr_features(r_peaks: np.ndarray, fs: float) -> pd.DataFrame:
    """RR-interval features for every beat; the first and last rows are NaN.

    Columns (seconds, or unitless for ratios):

    * ``pre_rr`` / ``post_rr`` - interval to the previous / next beat.
    * ``local_rr`` - mean of the last 10 RR intervals (up to the current beat).
    * ``global_rr`` - mean RR interval over the preceding 5 minutes.
    * ``pre_rr_ratio`` - ``pre_rr / local_rr``: prematurity (< 1 means early).
    * ``post_pre_ratio`` - ``post_rr / pre_rr``: compensatory pause (> 1 after V beats).
    * ``local_global_ratio`` - ``local_rr / global_rr``: recent rate change.
    """
    r = np.asarray(r_peaks, dtype=np.float64) / fs
    n = len(r)
    nan = np.full(n, np.nan)
    if n < 3:
        return pd.DataFrame({c: nan for c in _RR_COLUMNS})

    rr = np.diff(r)  # rr[i] is the interval ending at beat i + 1
    pre_rr, post_rr = nan.copy(), nan.copy()
    pre_rr[1:] = rr
    post_rr[:-1] = rr

    local = nan.copy()
    local[1:] = pd.Series(rr).rolling(LOCAL_RR_BEATS, min_periods=1).mean().to_numpy()
    glob = nan.copy()
    glob[1:] = _trailing_mean(rr, r[1:], GLOBAL_RR_WINDOW_S)

    out = pd.DataFrame(
        {
            "pre_rr": pre_rr,
            "post_rr": post_rr,
            "local_rr": local,
            "global_rr": glob,
            "pre_rr_ratio": pre_rr / local,
            "post_pre_ratio": post_rr / pre_rr,
            "local_global_ratio": local / glob,
        }
    )
    out.iloc[[0, -1]] = np.nan
    return out


_RR_COLUMNS = (
    "pre_rr",
    "post_rr",
    "local_rr",
    "global_rr",
    "pre_rr_ratio",
    "post_pre_ratio",
    "local_global_ratio",
)


def _qrs_width(beats: np.ndarray, pre: int, fs: float) -> np.ndarray:
    """Estimate QRS duration from the slope envelope around the R peak.

    The QRS spans the contiguous region around R where the absolute slope stays
    above 15% of its peak within +/-120 ms. This is an estimate for use as a
    feature, not a diagnostic measurement.
    """
    half = int(round(0.12 * fs))
    seg = beats[:, pre - half : pre + half + 1]
    slope = np.abs(np.gradient(seg, axis=1))
    above = slope >= 0.15 * slope.max(axis=1, keepdims=True)
    center = half
    widths = np.empty(len(beats))
    for i, row in enumerate(above):
        left = center
        while left > 0 and row[left - 1]:
            left -= 1
        right = center
        while right < len(row) - 1 and row[right + 1]:
            right += 1
        # The R peak itself has near-zero slope, so bridge gaps of up to 20 ms.
        gap = int(round(0.02 * fs))
        while left > 0 and row[max(0, left - gap) : left].any():
            left = max(0, left - gap) + int(np.argmax(row[max(0, left - gap) : left]))
            while left > 0 and row[left - 1]:
                left -= 1
        while right < len(row) - 1 and row[right + 1 : right + 1 + gap].any():
            right = right + 1 + int(np.argmax(row[right + 1 : right + 1 + gap]))
            while right < len(row) - 1 and row[right + 1]:
                right += 1
        widths[i] = (right - left + 1) / fs
    return widths


def morphology_features(beats: np.ndarray, fs: float, window: BeatWindow) -> pd.DataFrame:
    """Amplitude, width, area and shape statistics of each beat window (mV, s)."""
    pre, _ = window.samples(fs)
    qrs = beats[:, pre - int(0.05 * fs) : pre + int(0.05 * fs) + 1]
    t_wave = beats[:, pre + int(0.15 * fs) : pre + int(0.40 * fs)]
    p_wave = beats[:, : pre - int(0.07 * fs)]
    dt = 1.0 / fs
    return pd.DataFrame(
        {
            "r_amplitude": beats[:, pre],
            "qrs_max": qrs.max(axis=1),
            "qrs_min": qrs.min(axis=1),
            "qrs_peak_to_peak": np.ptp(qrs, axis=1),
            "qrs_width": _qrs_width(beats, pre, fs),
            "qrs_area": qrs.sum(axis=1) * dt,
            "qrs_abs_area": np.abs(qrs).sum(axis=1) * dt,
            "qrs_energy": (qrs**2).sum(axis=1) * dt,
            "t_max": t_wave.max(axis=1),
            "t_min": t_wave.min(axis=1),
            "p_max": p_wave.max(axis=1),
            "beat_skewness": stats.skew(beats, axis=1),
            "beat_kurtosis": stats.kurtosis(beats, axis=1),
        }
    )


def wavelet_features(beats: np.ndarray) -> pd.DataFrame:
    """Haar level-4 approximation coefficients of each beat window."""
    coeffs = pywt.wavedec(beats, WAVELET, level=WAVELET_LEVEL, axis=1)[0]
    return pd.DataFrame(coeffs, columns=[f"wt_{i}" for i in range(coeffs.shape[1])])


def template_features(beats: np.ndarray) -> pd.DataFrame:
    """Similarity of each beat to the record's median beat (label-free)."""
    template = np.median(beats, axis=0)
    b = beats - beats.mean(axis=1, keepdims=True)
    t = template - template.mean()
    denom = np.linalg.norm(b, axis=1) * np.linalg.norm(t)
    corr = np.divide(b @ t, denom, out=np.zeros(len(beats)), where=denom > 0)
    rms_diff = np.sqrt(np.mean((beats - template) ** 2, axis=1))
    amp_ratio = np.ptp(beats, axis=1) / max(np.ptp(template), 1e-9)
    return pd.DataFrame(
        {"template_corr": corr, "template_rms_diff": rms_diff, "template_amp_ratio": amp_ratio}
    )


def extract_features(
    signal: np.ndarray,
    r_peaks: np.ndarray,
    fs: float,
    window: BeatWindow = DEFAULT_WINDOW,
    already_preprocessed: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute features for every beat that can be fully described.

    Parameters
    ----------
    signal:
        Raw single-lead ECG (or preprocessed, with ``already_preprocessed=True``).
    r_peaks:
        R-peak sample indices: reference annotations or detector output.

    Returns
    -------
    (features, kept):
        Feature table with one row per kept beat, and the boolean mask of which
        entries of ``r_peaks`` were kept.
    """
    r_peaks = np.asarray(r_peaks, dtype=np.int64)
    if np.any(np.diff(r_peaks) <= 0):
        raise ValueError("r_peaks must be strictly increasing")
    clean = signal if already_preprocessed else preprocess(signal, fs)

    rr = rr_features(r_peaks, fs)
    kept = valid_beats(r_peaks, len(clean), fs, window)
    beats = extract_beat_windows(clean, r_peaks[kept], fs, window)

    features = pd.concat(
        [
            rr.loc[kept].reset_index(drop=True),
            morphology_features(beats, fs, window),
            wavelet_features(beats),
            template_features(beats),
        ],
        axis=1,
    )
    return features, kept


def record_features(rec: ECGRecord, window: BeatWindow = DEFAULT_WINDOW) -> pd.DataFrame:
    """Feature table for a record's annotated beats, with metadata and AAMI labels."""
    features, kept = extract_features(rec.signal, rec.beat_samples, rec.fs, window)
    symbols = rec.beat_symbols[kept]
    meta = pd.DataFrame(
        {
            "record": rec.name,
            "sample": rec.beat_samples[kept],
            "symbol": symbols,
            "label": [MITBIH_TO_AAMI[s] for s in symbols],
        }
    )
    return pd.concat([meta, features], axis=1)


def build_feature_table(records: Iterable[ECGRecord]) -> pd.DataFrame:
    """Concatenate :func:`record_features` over several records."""
    return pd.concat([record_features(rec) for rec in records], ignore_index=True)


def feature_columns(table: pd.DataFrame) -> list[str]:
    """Names of the feature columns (everything except metadata)."""
    return [c for c in table.columns if c not in META_COLUMNS]
