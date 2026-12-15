from __future__ import annotations

import numpy as np
import pytest

from ecg_analysis.data import load_record
from ecg_analysis.features import (
    DEFAULT_WINDOW,
    META_COLUMNS,
    BeatWindow,
    extract_beat_windows,
    extract_features,
    feature_columns,
    morphology_features,
    record_features,
    rr_features,
    template_features,
    valid_beats,
    wavelet_features,
)

from .conftest import FS, synthetic_ecg


def _gaussian_beat(width_s: float, amp: float = 1.0) -> np.ndarray:
    pre, post = DEFAULT_WINDOW.samples(FS)
    t = np.arange(-pre, post + 1) / FS
    return amp * np.exp(-(t**2) / (2 * width_s**2))


class TestRRFeatures:
    def test_regular_rhythm(self):
        r = np.arange(20) * 360  # exactly 1 s apart
        rr = rr_features(r, FS)
        inner = rr.iloc[1:-1]
        np.testing.assert_allclose(inner[["pre_rr", "post_rr", "local_rr", "global_rr"]], 1.0)
        np.testing.assert_allclose(
            inner[["pre_rr_ratio", "post_pre_ratio", "local_global_ratio"]], 1.0
        )
        assert rr.iloc[[0, -1]].isna().all().all()

    def test_premature_beat_with_compensatory_pause(self):
        r = (np.arange(20) * 360).astype(float)
        r[10] -= 108  # 300 ms early; next interval is 300 ms longer
        rr = rr_features(r.astype(int), FS)
        assert rr.loc[10, "pre_rr"] == pytest.approx(0.7)
        assert rr.loc[10, "post_rr"] == pytest.approx(1.3)
        assert rr.loc[10, "pre_rr_ratio"] < 0.75
        assert rr.loc[10, "post_pre_ratio"] == pytest.approx(1.3 / 0.7)

    def test_no_look_ahead(self):
        """Changing later beats must not change features of earlier beats (except post_rr)."""
        r = np.arange(30) * 360
        r2 = r.copy()
        r2[20:] += 100
        a, b = rr_features(r, FS), rr_features(r2, FS)
        causal = ["pre_rr", "local_rr", "global_rr", "pre_rr_ratio", "local_global_ratio"]
        np.testing.assert_allclose(a.loc[1:19, causal], b.loc[1:19, causal])

    def test_too_few_beats(self):
        assert rr_features(np.array([0, 360]), FS).isna().all().all()


class TestSegmentation:
    def test_valid_beats_excludes_edges_and_first_last(self):
        pre, post = DEFAULT_WINDOW.samples(FS)
        r = np.array([pre - 1, 500, 1000, 1500, 2000 - post])
        mask = valid_beats(r, 2000, FS, DEFAULT_WINDOW)
        np.testing.assert_array_equal(mask, [False, True, True, True, False])

    def test_windows_are_centred_on_r(self, clean_ecg):
        x, r_peaks, fs = clean_ecg
        beats = extract_beat_windows(x, r_peaks[1:-1], fs)
        pre, post = DEFAULT_WINDOW.samples(fs)
        assert beats.shape == (len(r_peaks) - 2, pre + post + 1)
        assert np.all(np.argmax(beats, axis=1) == pre)

    def test_window_out_of_bounds(self, clean_ecg):
        x, _, fs = clean_ecg
        with pytest.raises(ValueError):
            extract_beat_windows(x, np.array([5]), fs)


class TestMorphology:
    def test_wider_qrs_has_larger_width(self):
        beats = np.stack([_gaussian_beat(0.010), _gaussian_beat(0.030)])
        widths = morphology_features(beats, FS, DEFAULT_WINDOW)["qrs_width"].to_numpy()
        assert widths[1] > 2 * widths[0]

    def test_amplitudes(self):
        beats = np.stack([_gaussian_beat(0.01, amp=1.5), _gaussian_beat(0.01, amp=-0.8)])
        m = morphology_features(beats, FS, DEFAULT_WINDOW)
        np.testing.assert_allclose(m["r_amplitude"], [1.5, -0.8])
        np.testing.assert_allclose(m["qrs_peak_to_peak"], [1.5, 0.8], rtol=1e-3)


class TestTemplate:
    def test_identical_and_inverted_beats(self):
        normal = _gaussian_beat(0.01)
        beats = np.stack([normal] * 9 + [-normal])
        t = template_features(beats)
        assert t["template_corr"].iloc[0] == pytest.approx(1.0)
        assert t["template_corr"].iloc[-1] == pytest.approx(-1.0)
        assert t["template_rms_diff"].iloc[0] == pytest.approx(0.0)
        assert t["template_rms_diff"].iloc[-1] > 0


def test_wavelet_coefficient_count():
    beats = np.stack([_gaussian_beat(0.01)] * 3)
    w = wavelet_features(beats)
    assert w.shape == (3, int(np.ceil(beats.shape[1] / 2**4)))


class TestExtractFeatures:
    def test_table_shape_and_finiteness(self, clean_ecg):
        x, r_peaks, fs = clean_ecg
        features, kept = extract_features(x, r_peaks, fs)
        assert len(features) == kept.sum() == len(r_peaks) - 2
        assert np.isfinite(features.to_numpy()).all()

    def test_premature_wide_beat_stands_out(self):
        x, r_peaks = synthetic_ecg(duration_s=30)
        # Replace beat 15 with a wide, inverted, premature complex (V-like).
        v = r_peaks[15] - int(0.25 * FS)
        t = np.arange(len(x)) / FS
        r = r_peaks[15] / FS
        x = x - 1.2 * np.exp(-((t - r) ** 2) / (2 * 0.010**2))  # remove the normal R
        x = x - 1.0 * np.exp(-((t - v / FS) ** 2) / (2 * 0.035**2))
        peaks = r_peaks.copy()
        peaks[15] = v
        features, kept = extract_features(x, peaks, FS)
        row = int(np.flatnonzero(kept).tolist().index(15))
        others = features.drop(index=row)
        assert features.loc[row, "pre_rr_ratio"] < 0.8
        assert features.loc[row, "post_pre_ratio"] > 1.3
        assert features.loc[row, "template_corr"] < others["template_corr"].min()
        assert features.loc[row, "qrs_width"] > others["qrs_width"].max()

    def test_rejects_unsorted_peaks(self, clean_ecg):
        x, r_peaks, fs = clean_ecg
        with pytest.raises(ValueError):
            extract_features(x, r_peaks[::-1], fs)

    def test_custom_window(self, clean_ecg):
        x, r_peaks, fs = clean_ecg
        features, _ = extract_features(x, r_peaks, fs, BeatWindow(0.2, 0.3))
        assert np.isfinite(features.to_numpy()).all()


def test_record_features_labels(local_record):
    data_dir, _, r_peaks = local_record
    table = record_features(load_record("999", data_dir=data_dir, download=False))
    assert list(table.columns[:4]) == list(META_COLUMNS)
    assert len(table) == len(r_peaks) - 2
    assert table.set_index("sample").loc[r_peaks[3], "label"] == "V"
    assert table.set_index("sample").loc[r_peaks[5], "label"] == "S"
    assert set(feature_columns(table)).isdisjoint(META_COLUMNS)
