"""QRS (R-peak) detection with the Pan-Tompkins algorithm.

Pan J, Tompkins WJ. "A real-time QRS detection algorithm."
IEEE Trans Biomed Eng BME-32(3):230-236, 1985.

This is an offline implementation. The original was designed for real-time
use with causal filters; here every filter is zero-phase, so the
moving-window-integration peaks line up with the QRS complexes and no delay
compensation is needed. The decision logic follows the paper:

1. Band-pass 5-15 Hz to emphasise QRS energy over P/T waves and baseline drift.
2. Five-point derivative to capture QRS slope.
3. Squaring to make all values positive and emphasise large slopes.
4. Moving-window integration (150 ms) to merge the QRS into one lobe.
5. Adaptive signal/noise thresholds on the integrated signal, with a 200 ms
   refractory period, T-wave discrimination (360 ms), and search-back for
   missed beats when no QRS is found for 166% of the average RR interval.
6. Each accepted lobe is mapped back to the R-peak sample on a 0.5-40 Hz
   filtered ECG.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy import signal as sps

from ecg_analysis.preprocessing import bandpass_filter

# Timing parameters from Pan & Tompkins (1985), in seconds.
REFRACTORY_S = 0.200
T_WAVE_WINDOW_S = 0.360
INTEGRATION_WINDOW_S = 0.150
SEARCHBACK_RR_FACTOR = 1.66
LEARNING_PERIOD_S = 2.0
# Not in the original paper: a detection followed within this window by a
# stronger, steeper complex is treated as a P wave and replaced. The window is
# bounded by the longest normal P-to-R peak distance, so a premature beat that
# closely follows a normal beat does not replace it.
P_WAVE_WINDOW_S = 0.250


@dataclass(frozen=True)
class PanTompkinsResult:
    """Detected R peaks plus the intermediate signals, for inspection and plotting."""

    r_peaks: np.ndarray
    fs: float
    bandpassed: np.ndarray
    derivative: np.ndarray
    integrated: np.ndarray
    qrs_lobes: np.ndarray  # integrated-signal peaks that were classified as QRS

    @property
    def rr_intervals_s(self) -> np.ndarray:
        return np.diff(self.r_peaks) / self.fs

    @property
    def heart_rate_bpm(self) -> np.ndarray:
        """Instantaneous heart rate for each RR interval."""
        return 60.0 / self.rr_intervals_s


def _derivative(x: np.ndarray, fs: float) -> np.ndarray:
    """Five-point derivative from the paper, applied centered (zero delay)."""
    kernel = np.array([1.0, 2.0, 0.0, -2.0, -1.0]) * (fs / 8.0)
    return np.convolve(x, kernel, mode="same")  # convolution flips the kernel


def _samples(seconds: float, fs: float) -> int:
    return max(1, int(round(seconds * fs)))


class _AdaptiveThreshold:
    """Running signal/noise peak estimates (SPKI/NPKI) and the derived thresholds."""

    def __init__(self, signal_peak: float, noise_peak: float) -> None:
        self.signal_peak = signal_peak
        self.noise_peak = noise_peak
        self.irregular_rhythm = False

    @property
    def primary(self) -> float:
        thr = self.noise_peak + 0.25 * (self.signal_peak - self.noise_peak)
        # Pan & Tompkins: "for irregular heart rates, the first threshold of each
        # set is reduced by half to increase the detection sensitivity".
        return 0.5 * thr if self.irregular_rhythm else thr

    @property
    def secondary(self) -> float:
        return 0.5 * self.primary

    def update_signal(self, value: float, searchback: bool = False) -> None:
        weight = 0.25 if searchback else 0.125
        self.signal_peak = weight * value + (1 - weight) * self.signal_peak

    def update_noise(self, value: float) -> None:
        self.noise_peak = 0.125 * value + 0.875 * self.noise_peak


class _RRTracker:
    """Average RR interval over the last 8 beats, ignoring outliers.

    Mirrors RR AVERAGE2 in the paper: only intervals within 92-116% of the
    current average count, so ectopic beats do not distort the search-back limit.
    Until 8 regular intervals are known, all intervals are used.
    """

    def __init__(self, n: int = 8) -> None:
        self.n = n
        self.recent: list[float] = []
        self.regular: list[float] = []

    def add(self, rr: float) -> bool:
        """Record an RR interval; return True if it was regular."""
        self.recent = (self.recent + [rr])[-self.n :]
        avg = self.average
        regular = avg is None or 0.92 * avg <= rr <= 1.16 * avg
        if regular:
            self.regular = (self.regular + [rr])[-self.n :]
        return regular

    def replace_last(self, rr: float) -> bool:
        """Replace the most recent interval, e.g. after a detection is corrected."""
        if self.recent:
            last = self.recent.pop()
            if self.regular and self.regular[-1] == last:
                self.regular.pop()
        return self.add(rr)

    @property
    def average(self) -> float | None:
        if len(self.regular) >= self.n:
            return float(np.mean(self.regular))
        if self.recent:
            return float(np.mean(self.recent))
        return None


def _locate_r_peak(ecg: np.ndarray, center: int, half_window: int) -> int:
    """Largest absolute deflection near ``center``; handles negative QRS complexes."""
    lo = max(0, center - half_window)
    hi = min(len(ecg), center + half_window + 1)
    segment = ecg[lo:hi]
    # Measure deflection relative to the segment median, so a residual offset
    # does not bias the choice between the positive and negative lobes.
    return lo + int(np.argmax(np.abs(segment - np.median(segment))))


def _enforce_refractory(
    r_peaks: np.ndarray, lobes: np.ndarray, integrated: np.ndarray, refractory: int
) -> tuple[np.ndarray, np.ndarray]:
    """Two lobes can map to nearly the same complex; keep the stronger of any pair
    of R peaks closer than the refractory period."""
    order = np.argsort(r_peaks, kind="stable")
    r_peaks, lobes = r_peaks[order], lobes[order]
    keep: list[int] = []
    for i in range(len(r_peaks)):
        if keep and r_peaks[i] - r_peaks[keep[-1]] < refractory:
            if integrated[lobes[i]] > integrated[lobes[keep[-1]]]:
                keep[-1] = i
        else:
            keep.append(i)
    return r_peaks[keep], lobes[keep]


def pan_tompkins(ecg: np.ndarray, fs: float) -> PanTompkinsResult:
    """Detect R peaks in a single-lead ECG.

    Parameters
    ----------
    ecg:
        1-D ECG signal, raw or preprocessed (the detector applies its own filtering).
    fs:
        Sampling frequency in Hz.

    Returns
    -------
    PanTompkinsResult
        ``r_peaks`` holds sample indices of detected R peaks, sorted.
    """
    ecg = np.asarray(ecg, dtype=np.float64)
    if ecg.ndim != 1:
        raise ValueError(f"Expected a 1-D signal, got shape {ecg.shape}")
    if len(ecg) < _samples(1.0, fs):
        raise ValueError("Signal must be at least 1 second long")

    bandpassed = bandpass_filter(ecg, fs, 5.0, 15.0, order=2)
    derivative = _derivative(bandpassed, fs)
    integrated = ndimage.uniform_filter1d(
        derivative**2, size=_samples(INTEGRATION_WINDOW_S, fs), mode="nearest"
    )

    refractory = _samples(REFRACTORY_S, fs)
    t_window = _samples(T_WAVE_WINDOW_S, fs)
    slope_window = _samples(0.075, fs)
    p_window = _samples(P_WAVE_WINDOW_S, fs)

    candidates, _ = sps.find_peaks(integrated, distance=refractory)
    empty = np.array([], dtype=np.int64)
    if len(candidates) == 0:
        return PanTompkinsResult(empty, fs, bandpassed, derivative, integrated, empty)

    learning = integrated[: _samples(LEARNING_PERIOD_S, fs)]
    threshold = _AdaptiveThreshold(
        signal_peak=0.25 * learning.max(), noise_peak=0.5 * learning.mean()
    )
    rr = _RRTracker()

    def max_slope(peak: int) -> float:
        return float(np.max(np.abs(derivative[max(0, peak - slope_window) : peak + 1])))

    def is_t_wave(peak: int, last_qrs: int) -> bool:
        return peak - last_qrs < t_window and max_slope(peak) < 0.5 * max_slope(last_qrs)

    def _supersedes(peak: int, last_qrs: int) -> bool:
        return (
            peak - last_qrs < p_window
            and integrated[peak] > integrated[last_qrs]
            and max_slope(peak) > max_slope(last_qrs)
        )

    qrs: list[int] = []
    rejected: list[int] = []  # sub-threshold candidates since the last QRS, for search-back

    for peak in candidates:
        # Search-back: if too long has passed since the last beat, the highest
        # rejected candidate above the secondary threshold is taken as a missed QRS.
        rr_avg = rr.average
        if qrs and rr_avg is not None and peak - qrs[-1] > SEARCHBACK_RR_FACTOR * rr_avg * fs:
            eligible = [
                c
                for c in rejected
                if integrated[c] > threshold.secondary
                and c - qrs[-1] >= refractory
                and peak - c >= refractory
                and not is_t_wave(c, qrs[-1])
            ]
            if eligible:
                missed = max(eligible, key=lambda c: integrated[c])
                threshold.update_signal(integrated[missed], searchback=True)
                threshold.irregular_rhythm = not rr.add((missed - qrs[-1]) / fs)
                qrs.append(missed)
            rejected = [c for c in rejected if c > qrs[-1]]

        value = integrated[peak]
        if value > threshold.primary and not (qrs and is_t_wave(peak, qrs[-1])):
            threshold.update_signal(value)
            if qrs and _supersedes(peak, qrs[-1]):
                # The previous detection was most likely a P wave or noise spike
                # just ahead of this, stronger and steeper, QRS: replace it.
                if len(qrs) > 1:
                    threshold.irregular_rhythm = not rr.replace_last((peak - qrs[-2]) / fs)
                qrs[-1] = peak
            else:
                if qrs:
                    threshold.irregular_rhythm = not rr.add((peak - qrs[-1]) / fs)
                qrs.append(peak)
            rejected = []
        else:
            threshold.update_noise(value)
            rejected.append(peak)

    qrs_lobes = np.asarray(qrs, dtype=np.int64)

    # Map each integrated-signal lobe to the R peak on a diagnostic-band ECG.
    diagnostic = bandpass_filter(ecg, fs, 0.5, 40.0)
    half_window = _samples(INTEGRATION_WINDOW_S / 2 + 0.03, fs)
    r_peaks = np.array(
        [_locate_r_peak(diagnostic, p, half_window) for p in qrs_lobes], dtype=np.int64
    )
    r_peaks, qrs_lobes = _enforce_refractory(r_peaks, qrs_lobes, integrated, refractory)

    return PanTompkinsResult(r_peaks, fs, bandpassed, derivative, integrated, qrs_lobes)
