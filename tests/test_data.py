from __future__ import annotations

import numpy as np
import pytest
import wfdb

from ecg_analysis import config
from ecg_analysis.data import load_record, record_is_downloaded

from .conftest import FS, synthetic_ecg


class TestConfig:
    def test_record_count(self):
        assert len(config.ALL_RECORDS) == 48
        assert len(set(config.ALL_RECORDS)) == 48

    def test_inter_patient_split_is_disjoint_and_excludes_paced(self):
        ds1, ds2 = set(config.DS1_TRAIN), set(config.DS2_TEST)
        assert not ds1 & ds2
        assert len(ds1) == len(ds2) == 22
        assert ds1 | ds2 == set(config.ALL_RECORDS) - config.PACED_RECORDS

    def test_aami_mapping_targets_valid_classes(self):
        assert set(config.MITBIH_TO_AAMI.values()) == set(config.AAMI_CLASSES)


@pytest.fixture
def local_record(tmp_path):
    """Write a synthetic two-lead WFDB record with annotations to a temp dir."""
    x, r_peaks = synthetic_ecg(duration_s=10.0)
    signals = np.column_stack([x, 0.5 * x])
    wfdb.wrsamp(
        "999",
        fs=FS,
        units=["mV", "mV"],
        sig_name=["MLII", "V1"],
        p_signal=signals,
        fmt=["212", "212"],
        write_dir=str(tmp_path),
    )
    # Mix of beats plus a non-beat rhythm annotation ("+") that must be dropped.
    symbols = ["N"] * len(r_peaks)
    symbols[3], symbols[5] = "V", "A"
    samples = np.concatenate([[10], r_peaks])
    wfdb.wrann(
        "999",
        "atr",
        sample=samples,
        symbol=["+", *symbols],
        aux_note=["(N", *[""] * len(r_peaks)],
        write_dir=str(tmp_path),
    )
    return tmp_path, x, r_peaks


class TestLoadRecord:
    def test_loads_signal_and_beats(self, local_record):
        data_dir, x, r_peaks = local_record
        rec = load_record("999", data_dir=data_dir, download=False)
        assert rec.fs == FS
        assert rec.lead == "MLII"
        np.testing.assert_allclose(rec.signal, x, atol=0.01)  # 212-format quantization
        np.testing.assert_array_equal(rec.beat_samples, r_peaks)  # "+" dropped
        assert rec.class_counts() == {"N": len(r_peaks) - 2, "S": 1, "V": 1, "F": 0, "Q": 0}

    def test_selects_lead_by_name(self, local_record):
        data_dir, x, _ = local_record
        rec = load_record("999", data_dir=data_dir, lead="V1", download=False)
        np.testing.assert_allclose(rec.signal, 0.5 * x, atol=0.01)

    def test_missing_lead(self, local_record):
        with pytest.raises(ValueError, match="not in record"):
            load_record("999", data_dir=local_record[0], lead="V5", download=False)

    def test_vf_intervals(self, local_record):
        rec = load_record("999", data_dir=local_record[0], download=False)
        assert rec.vf_intervals.shape == (0, 2)

    def test_missing_record_without_download(self, tmp_path):
        assert not record_is_downloaded("100", tmp_path)
        with pytest.raises(FileNotFoundError):
            load_record("100", data_dir=tmp_path, download=False)


@pytest.mark.network
def test_physionet_record_100(tmp_path):
    rec = load_record("100", data_dir=tmp_path, sampto=360 * 60)
    assert rec.fs == 360
    assert rec.lead == "MLII"
    assert 60 <= len(rec.beat_samples) <= 90  # ~75 bpm over the first minute
    assert rec.class_counts()["N"] > 0


def test_vf_interval_pairing():
    from ecg_analysis.data import _vf_intervals

    symbols = np.array(["N", "[", "!", "]", "N", "[", "!"])
    samples = np.array([10, 100, 150, 200, 300, 400, 450])
    np.testing.assert_array_equal(
        _vf_intervals(symbols, samples, n_samples=1000), [[100, 201], [400, 1000]]
    )
