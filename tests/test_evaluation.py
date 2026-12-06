from __future__ import annotations

import numpy as np
import pytest

from ecg_analysis.evaluation import DetectionMetrics, evaluate_detection, match_beats

FS = 360.0


class TestMatchBeats:
    def test_exact_match(self):
        ref = np.array([100, 400, 700])
        ri, di = match_beats(ref, ref.copy(), tolerance=10)
        np.testing.assert_array_equal(ri, [0, 1, 2])
        np.testing.assert_array_equal(di, [0, 1, 2])

    def test_one_to_one_closest_wins(self):
        # Two detections near one reference beat: only the closer one matches.
        ri, di = match_beats(np.array([100]), np.array([95, 102]), tolerance=10)
        np.testing.assert_array_equal(ri, [0])
        np.testing.assert_array_equal(di, [1])

    def test_outside_tolerance_does_not_match(self):
        ri, _ = match_beats(np.array([100]), np.array([200]), tolerance=10)
        assert len(ri) == 0

    @pytest.mark.parametrize("ref,det", [([], [1, 2]), ([1, 2], []), ([], [])])
    def test_empty_inputs(self, ref, det):
        ri, di = match_beats(np.array(ref), np.array(det), tolerance=10)
        assert len(ri) == len(di) == 0


class TestEvaluateDetection:
    def test_counts_and_rates(self):
        ref = np.arange(1, 11) * 360  # 10 beats, one per second
        det = np.concatenate([ref[:8] + 5, [ref[-1] + 150]])  # 8 hits, 2 misses, 1 extra
        m = evaluate_detection(ref, det, FS)
        assert (m.tp, m.fp, m.fn) == (8, 1, 2)
        assert m.sensitivity == pytest.approx(0.8)
        assert m.positive_predictivity == pytest.approx(8 / 9)
        assert m.f1 == pytest.approx(16 / 19)
        assert m.error_rate == pytest.approx(0.3)
        assert m.mean_abs_error_ms == pytest.approx(5 / FS * 1000)

    def test_aami_tolerance_is_150ms(self):
        ref = np.array([1000])
        assert evaluate_detection(ref, ref + 54, FS).tp == 1  # 150 ms
        assert evaluate_detection(ref, ref + 55, FS).tp == 0

    def test_excluded_intervals_are_ignored(self):
        ref = np.array([360, 720, 1080])
        det = np.array([360, 720, 900, 950, 1080])  # two spurious detections in a VF episode
        vf = np.array([[850, 1000]])
        m = evaluate_detection(ref, det, FS, exclude_intervals=vf)
        assert (m.tp, m.fp, m.fn) == (3, 0, 0)

    def test_pooling_metrics(self):
        a = DetectionMetrics(tp=90, fp=5, fn=10, mean_abs_error_ms=2.0)
        b = DetectionMetrics(tp=10, fp=0, fn=0, mean_abs_error_ms=12.0)
        total = a + b
        assert (total.tp, total.fp, total.fn) == (100, 5, 10)
        assert total.mean_abs_error_ms == pytest.approx(3.0)

    def test_no_reference_beats(self):
        m = evaluate_detection(np.array([]), np.array([5]), FS)
        assert np.isnan(m.sensitivity)
        assert m.positive_predictivity == 0.0
