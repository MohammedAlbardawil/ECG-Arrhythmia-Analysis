from __future__ import annotations

import numpy as np
import pytest

from ecg_analysis.detection import pan_tompkins
from ecg_analysis.evaluation import evaluate_detection

from .conftest import FS, synthetic_ecg

TOLERANCE_SAMPLES = 4  # ~11 ms


def _assert_detects_all(r_peaks: np.ndarray, truth: np.ndarray, fs: float = FS) -> None:
    m = evaluate_detection(truth, r_peaks, fs, tolerance_s=TOLERANCE_SAMPLES / fs)
    assert (m.fp, m.fn) == (0, 0), f"tp={m.tp} fp={m.fp} fn={m.fn}"


class TestPanTompkins:
    def test_clean_signal(self, clean_ecg):
        x, truth, fs = clean_ecg
        _assert_detects_all(pan_tompkins(x, fs).r_peaks, truth)

    @pytest.mark.parametrize("bpm", [40, 72, 120, 180])
    def test_heart_rates(self, bpm):
        x, truth = synthetic_ecg(duration_s=20, heart_rate_bpm=bpm)
        res = pan_tompkins(x, FS)
        _assert_detects_all(res.r_peaks, truth)
        assert np.median(res.heart_rate_bpm) == pytest.approx(bpm, rel=0.02)

    @pytest.mark.parametrize("fs", [250.0, 360.0, 500.0])
    def test_sampling_rates(self, fs):
        x, truth = synthetic_ecg(duration_s=15, fs=fs)
        _assert_detects_all(pan_tompkins(x, fs).r_peaks, truth, fs)

    def test_robust_to_noise_and_baseline_wander(self, clean_ecg):
        x, truth, fs = clean_ecg
        rng = np.random.default_rng(42)
        t = np.arange(len(x)) / fs
        noisy = (
            x
            + 0.6 * np.sin(2 * np.pi * 0.25 * t)
            + 0.15 * np.sin(2 * np.pi * 60 * t)
            + 0.05 * rng.standard_normal(len(x))
        )
        _assert_detects_all(pan_tompkins(noisy, fs).r_peaks, truth)

    def test_inverted_qrs(self, clean_ecg):
        x, truth, fs = clean_ecg
        _assert_detects_all(pan_tompkins(-x, fs).r_peaks, truth)

    def test_amplitude_invariant(self, clean_ecg):
        x, truth, fs = clean_ecg
        for scale in (0.05, 20.0):
            _assert_detects_all(pan_tompkins(scale * x, fs).r_peaks, truth)

    def test_searchback_recovers_low_amplitude_beat(self):
        x, truth = synthetic_ecg(duration_s=20)
        # Shrink one beat to 45% amplitude, i.e. ~20% of the integrated energy
        # (squaring): below the primary threshold (~25% of the signal level) but
        # above the secondary one (~12.5%). The gap exceeds 166% of the RR
        # average, so search-back should recover it.
        r = truth[10]
        window = slice(r - 120, r + 120)
        x = x.copy()
        x[window] *= 0.45
        _assert_detects_all(pan_tompkins(x, FS).r_peaks, truth)

    def test_tall_t_waves_are_not_detected(self):
        x, truth = synthetic_ecg(duration_s=20)
        t = np.arange(len(x)) / FS
        for r in truth / FS:  # add a T wave as tall as the R wave
            x += 0.9 * np.exp(-((t - r - 0.25) ** 2) / (2 * 0.04**2))
        _assert_detects_all(pan_tompkins(x, FS).r_peaks, truth)

    def test_flat_signal_returns_no_beats(self):
        assert len(pan_tompkins(np.zeros(int(10 * FS)), FS).r_peaks) == 0

    def test_intermediate_signals_have_input_length(self, clean_ecg):
        x, _, fs = clean_ecg
        res = pan_tompkins(x, fs)
        assert len(res.bandpassed) == len(res.derivative) == len(res.integrated) == len(x)

    @pytest.mark.parametrize("bad", [np.zeros((100, 2)), np.zeros(100)])
    def test_rejects_invalid_input(self, bad):
        with pytest.raises(ValueError):
            pan_tompkins(bad, FS)


@pytest.mark.network
def test_mitdb_record_100(tmp_path):
    from ecg_analysis.data import load_record

    rec = load_record("100", data_dir=tmp_path)
    m = evaluate_detection(rec.beat_samples, pan_tompkins(rec.signal, rec.fs).r_peaks, rec.fs)
    assert m.sensitivity > 0.995
    assert m.positive_predictivity > 0.995
