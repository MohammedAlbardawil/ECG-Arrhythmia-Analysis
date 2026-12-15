from __future__ import annotations

import numpy as np
import pytest

from ecg_analysis.preprocessing import (
    PreprocessingConfig,
    bandpass_filter,
    estimate_baseline,
    normalize,
    notch_filter,
    preprocess,
    remove_baseline_wander,
)

FS = 360.0


def _tone(freq_hz: float, duration_s: float = 10.0, amp: float = 1.0) -> np.ndarray:
    t = np.arange(int(duration_s * FS)) / FS
    return amp * np.sin(2 * np.pi * freq_hz * t)


def _rms(x: np.ndarray, trim: int = 360) -> float:
    """RMS excluding the edges, where zero-phase filters have transients."""
    return float(np.sqrt(np.mean(x[trim:-trim] ** 2)))


class TestBandpass:
    def test_passes_in_band(self):
        x = _tone(10.0)
        assert _rms(bandpass_filter(x, FS)) == pytest.approx(_rms(x), rel=0.02)

    @pytest.mark.parametrize("freq", [0.05, 100.0])
    def test_attenuates_out_of_band(self, freq):
        x = _tone(freq)
        assert _rms(bandpass_filter(x, FS)) < 0.05 * _rms(x)

    def test_zero_phase_preserves_r_peaks(self, clean_ecg):
        x, r_peaks, fs = clean_ecg
        y = bandpass_filter(x, fs)
        for r in r_peaks:
            window = slice(r - 10, r + 11)
            assert np.argmax(y[window]) - 10 == 0

    @pytest.mark.parametrize("low,high", [(0.0, 40.0), (40.0, 10.0), (0.5, 180.0)])
    def test_rejects_invalid_band(self, low, high):
        with pytest.raises(ValueError):
            bandpass_filter(_tone(10.0), FS, low, high)


class TestNotch:
    def test_removes_powerline(self):
        x = _tone(60.0)
        assert _rms(notch_filter(x, FS, 60.0)) < 0.05 * _rms(x)

    def test_keeps_other_frequencies(self):
        x = _tone(15.0)
        assert _rms(notch_filter(x, FS, 60.0)) == pytest.approx(_rms(x), rel=0.02)


class TestBaseline:
    def test_removes_slow_drift(self, clean_ecg):
        x, _, fs = clean_ecg
        drift = 0.8 * np.sin(2 * np.pi * 0.15 * np.arange(len(x)) / fs) + 0.3
        recovered = remove_baseline_wander(x + drift, fs)
        error = recovered - remove_baseline_wander(x, fs)
        assert _rms(error) < 0.05

    def test_baseline_of_clean_ecg_is_flat(self, clean_ecg):
        x, _, fs = clean_ecg
        baseline = estimate_baseline(x, fs)
        assert np.max(np.abs(baseline[360:-360])) < 0.05


class TestNormalize:
    def test_zscore(self):
        y = normalize(_tone(5.0, amp=3.0) + 2.0, "zscore")
        assert y.mean() == pytest.approx(0.0, abs=1e-9)
        assert y.std() == pytest.approx(1.0)

    def test_minmax(self):
        y = normalize(_tone(5.0, amp=3.0), "minmax")
        assert y.min() == pytest.approx(0.0)
        assert y.max() == pytest.approx(1.0)

    @pytest.mark.parametrize("method", ["zscore", "minmax"])
    def test_constant_signal_does_not_divide_by_zero(self, method):
        assert np.all(normalize(np.ones(100), method) == 0)

    def test_unknown_method(self):
        with pytest.raises(ValueError):
            normalize(np.ones(10), "bogus")  # type: ignore[arg-type]


class TestPipeline:
    def test_denoises_realistic_contamination(self, clean_ecg):
        x, r_peaks, fs = clean_ecg
        rng = np.random.default_rng(0)
        t = np.arange(len(x)) / fs
        noisy = (
            x
            + 0.5 * np.sin(2 * np.pi * 0.2 * t)  # respiration baseline wander
            + 0.2 * np.sin(2 * np.pi * 60 * t)  # power-line interference
            + 0.02 * rng.standard_normal(len(x))  # broadband noise
        )
        reference = preprocess(x, fs)
        cleaned = preprocess(noisy, fs)
        assert _rms(cleaned - reference) < 0.1 * _rms(noisy - x)
        # R peaks remain the local maxima after cleaning.
        for r in r_peaks:
            assert abs(np.argmax(cleaned[r - 20 : r + 21]) - 20) <= 1

    def test_steps_can_be_disabled(self, clean_ecg):
        x, _, fs = clean_ecg
        cfg = PreprocessingConfig(baseline_removal=False, notch_hz=None, bandpass_hz=None)
        np.testing.assert_allclose(preprocess(x, fs, cfg), x)

    def test_rejects_2d_input(self):
        with pytest.raises(ValueError):
            preprocess(np.zeros((10, 2)), FS)
