from __future__ import annotations

import numpy as np
import pytest

from ecg_analysis import config
from ecg_analysis.data import load_record, record_is_downloaded

from .conftest import FS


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


class TestDatabases:
    def test_svdb_record_list(self):
        assert len(config.SVDB_RECORDS) == 78
        assert not set(config.SVDB_RECORDS) & set(config.ALL_RECORDS)
        assert config.DATABASES["svdb"].default_lead == "ECG1"

    def test_unknown_database(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown database"):
            load_record("100", data_dir=tmp_path, database="nope", download=False)

    def test_resampling_rescales_annotations(self, local_record):
        data_dir, x, r_peaks = local_record
        rec = load_record("999", data_dir=data_dir, download=False)
        up = load_record("999", data_dir=data_dir, download=False, target_fs=2 * rec.fs)
        assert up.fs == 2 * rec.fs
        assert len(up.signal) == 2 * len(rec.signal)
        np.testing.assert_array_equal(up.beat_samples, 2 * rec.beat_samples)
        # The R peaks still sit on the signal maxima after resampling.
        assert np.all(np.abs(up.signal[up.beat_samples] - rec.signal[rec.beat_samples]) < 0.1)
        assert up.metadata["original_fs"] == rec.fs
