"""ECG signal conditioning: noise filtering, baseline-wander removal, normalization.

All filters are zero-phase (applied forward and backward), so they do not shift
R-peak positions in time. This matters because later steps compare detected
peaks to reference annotations with a tolerance of a few tens of milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage, signal

NormalizationMethod = Literal["zscore", "minmax", "none"]


def _validate(x: np.ndarray, fs: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"Expected a 1-D signal, got shape {x.shape}")
    if fs <= 0:
        raise ValueError(f"Sampling rate must be positive, got {fs}")
    return x


def bandpass_filter(
    x: np.ndarray,
    fs: float,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 3,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter.

    The default 0.5-40 Hz band keeps the diagnostic content of the QRS complex,
    P and T waves while removing baseline drift and high-frequency muscle noise.
    """
    x = _validate(x, fs)
    nyquist = fs / 2
    if not 0 < low_hz < high_hz < nyquist:
        raise ValueError(f"Need 0 < low_hz < high_hz < {nyquist} Hz (Nyquist)")
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, padtype="even", padlen=_padlen(len(x), fs, low_hz))


def notch_filter(
    x: np.ndarray, fs: float, freq_hz: float = 60.0, quality: float = 30.0
) -> np.ndarray:
    """Zero-phase IIR notch filter for power-line interference.

    MIT-BIH was recorded in the USA, so the default is 60 Hz; use 50 Hz for
    recordings from regions with 50 Hz mains.
    """
    x = _validate(x, fs)
    if not 0 < freq_hz < fs / 2:
        raise ValueError(f"Notch frequency must be between 0 and {fs / 2} Hz")
    b, a = signal.iirnotch(freq_hz, quality, fs=fs)
    bandwidth_hz = freq_hz / quality
    return signal.filtfilt(b, a, x, padtype="even", padlen=_padlen(len(x), fs, bandwidth_hz))


def _padlen(n_samples: int, fs: float, slowest_hz: float) -> int:
    """Padding long enough for the slowest filter component to settle.

    SciPy's default padding (a few dozen samples) leaves multi-second edge
    transients when a high-pass corner is as low as 0.5 Hz. Mirroring the
    signal ("even" padding) over ~3 time constants avoids that.
    """
    return min(n_samples - 1, int(3 * fs / slowest_hz))


def _odd_window(duration_s: float, fs: float) -> int:
    n = max(1, int(round(duration_s * fs)))
    return n if n % 2 == 1 else n + 1


def estimate_baseline(
    x: np.ndarray, fs: float, qrs_window_s: float = 0.2, t_window_s: float = 0.6
) -> np.ndarray:
    """Estimate baseline wander with two cascaded median filters.

    The 200 ms filter removes QRS complexes and P waves; the 600 ms filter then
    removes T waves, leaving the slow baseline (de Chazal et al., 2004).
    """
    x = _validate(x, fs)
    stage1 = ndimage.median_filter(x, size=_odd_window(qrs_window_s, fs), mode="nearest")
    return ndimage.median_filter(stage1, size=_odd_window(t_window_s, fs), mode="nearest")


def remove_baseline_wander(x: np.ndarray, fs: float, **kwargs: float) -> np.ndarray:
    """Subtract the median-filter baseline estimate from the signal."""
    x = _validate(x, fs)
    return x - estimate_baseline(x, fs, **kwargs)


def normalize(x: np.ndarray, method: NormalizationMethod = "zscore") -> np.ndarray:
    """Scale a signal by z-score or to the range [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    if method == "none":
        return x.copy()
    if method == "zscore":
        std = x.std()
        return (x - x.mean()) / std if std > 0 else np.zeros_like(x)
    if method == "minmax":
        span = np.ptp(x)
        return (x - x.min()) / span if span > 0 else np.zeros_like(x)
    raise ValueError(f"Unknown normalization method: {method!r}")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Parameters for :func:`preprocess`. Set a field to ``None`` to skip that step."""

    baseline_removal: bool = True
    notch_hz: float | None = 60.0
    bandpass_hz: tuple[float, float] | None = (0.5, 40.0)
    bandpass_order: int = 3
    normalization: NormalizationMethod = "none"


def preprocess(x: np.ndarray, fs: float, config: PreprocessingConfig | None = None) -> np.ndarray:
    """Run the standard conditioning pipeline.

    Order: baseline-wander removal, power-line notch, band-pass, normalization.
    Normalization is off by default so amplitudes stay in millivolts, which
    keeps amplitude features physically meaningful.
    """
    cfg = config or PreprocessingConfig()
    y = _validate(x, fs)
    if cfg.baseline_removal:
        y = remove_baseline_wander(y, fs)
    if cfg.notch_hz is not None and cfg.notch_hz < fs / 2:
        y = notch_filter(y, fs, cfg.notch_hz)
    if cfg.bandpass_hz is not None:
        y = bandpass_filter(y, fs, *cfg.bandpass_hz, order=cfg.bandpass_order)
    return normalize(y, cfg.normalization)
