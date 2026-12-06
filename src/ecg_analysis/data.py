"""Download and load MIT-BIH Arrhythmia Database records."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import wfdb

from ecg_analysis.config import (
    AAMI_CLASSES,
    ALL_RECORDS,
    DEFAULT_DATA_DIR,
    MITBIH_TO_AAMI,
    PHYSIONET_DB,
)

logger = logging.getLogger(__name__)

DEFAULT_LEAD = "MLII"
_RECORD_SUFFIXES = (".hea", ".dat", ".atr")


@dataclass(frozen=True)
class ECGRecord:
    """A single-lead ECG record with its reference beat annotations.

    Attributes
    ----------
    name:
        Record identifier, e.g. ``"100"``.
    signal:
        1-D signal in millivolts.
    fs:
        Sampling frequency in Hz.
    lead:
        Name of the lead held in ``signal``.
    beat_samples:
        Sample indices of annotated beats (R-peak locations).
    beat_symbols:
        Original MIT-BIH annotation symbol for each beat.
    vf_intervals:
        ``(n, 2)`` array of ``[start, end)`` sample ranges of ventricular
        flutter/fibrillation, marked by ``[`` and ``]`` annotations. AAMI EC57
        excludes these from QRS-detection scoring.
    """

    name: str
    signal: np.ndarray
    fs: float
    lead: str
    beat_samples: np.ndarray
    beat_symbols: np.ndarray
    vf_intervals: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int64))
    metadata: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return len(self.signal) / self.fs

    @property
    def time_s(self) -> np.ndarray:
        return np.arange(len(self.signal)) / self.fs

    @property
    def aami_labels(self) -> np.ndarray:
        """AAMI EC57 class for each annotated beat."""
        return np.array([MITBIH_TO_AAMI[s] for s in self.beat_symbols], dtype="<U1")

    def class_counts(self) -> dict[str, int]:
        labels = self.aami_labels
        return {c: int(np.sum(labels == c)) for c in AAMI_CLASSES}


def _vf_intervals(symbols: np.ndarray, samples: np.ndarray, n_samples: int) -> np.ndarray:
    """Pair ``[`` (VF onset) and ``]`` (VF end) annotations into sample ranges.

    An episode still open at the end of the signal runs to the last sample.
    """
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for sym, sample in zip(symbols, samples, strict=True):
        if sym == "[" and start is None:
            start = int(sample)
        elif sym == "]" and start is not None:
            intervals.append((start, int(sample) + 1))
            start = None
    if start is not None:
        intervals.append((start, n_samples))
    return np.array(intervals, dtype=np.int64).reshape(-1, 2)


def record_is_downloaded(record: str, data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    return all((Path(data_dir) / f"{record}{suffix}").exists() for suffix in _RECORD_SUFFIXES)


def download_records(
    records: Iterable[str] = ALL_RECORDS,
    data_dir: Path = DEFAULT_DATA_DIR,
    overwrite: bool = False,
) -> list[str]:
    """Download records from PhysioNet, skipping any already present.

    Returns the list of records that were downloaded.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    unknown = sorted(set(records) - set(ALL_RECORDS))
    if unknown:
        raise ValueError(f"Unknown MIT-BIH record(s): {', '.join(unknown)}")

    missing = [r for r in records if overwrite or not record_is_downloaded(r, data_dir)]
    if not missing:
        logger.info("All requested records already present in %s", data_dir)
        return []

    logger.info("Downloading %d record(s) to %s", len(missing), data_dir)
    wfdb.download_records(
        PHYSIONET_DB,
        data_dir,
        records=list(missing),
        annotators=["atr"],
        keep_subdirs=False,
        overwrite=overwrite,
    )
    return missing


def load_record(
    record: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    lead: str = DEFAULT_LEAD,
    download: bool = True,
    sampto: int | None = None,
) -> ECGRecord:
    """Load one lead of a record and its beat annotations.

    Non-beat annotations (rhythm changes, noise markers, etc.) are dropped, so
    ``beat_samples`` and ``beat_symbols`` contain only heartbeats that map to an
    AAMI class.

    Parameters
    ----------
    record:
        Record identifier, e.g. ``"100"``.
    data_dir:
        Directory containing (or to receive) the WFDB files.
    lead:
        Lead name to extract. MLII is present in 46 of the 48 records; records
        102 and 104 lack it (their first lead is V5).
    download:
        Fetch the record from PhysioNet if it is not on disk.
    sampto:
        Optional last sample to read, for working with a short excerpt.
    """
    data_dir = Path(data_dir)
    if not record_is_downloaded(record, data_dir):
        if not download:
            raise FileNotFoundError(f"Record {record} not found in {data_dir}")
        download_records([record], data_dir)

    path = data_dir / record
    try:
        rec = wfdb.read_record(path, layout="uniform", stop=sampto, channel_names=[lead])
    except ValueError as exc:
        raise ValueError(f"Lead {lead!r} not in record {record}: {exc}") from exc
    signal = np.asarray(rec.signals.values, dtype=np.float64)[:, 0]
    meta = rec.metadata

    ann = wfdb.read_annotations(path, annotator="atr", stop=sampto)
    symbols = np.asarray(ann.symbols)
    samples = np.asarray(ann.sample_indices, dtype=np.int64)
    is_beat = np.isin(symbols, list(MITBIH_TO_AAMI))

    return ECGRecord(
        name=record,
        signal=signal,
        fs=float(meta.fs),
        lead=lead,
        beat_samples=samples[is_beat],
        beat_symbols=symbols[is_beat],
        vf_intervals=_vf_intervals(symbols, samples, len(signal)),
        metadata={"units": meta.signals[0].units, "comments": list(meta.comments)},
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point: download MIT-BIH records."""
    parser = argparse.ArgumentParser(description="Download the MIT-BIH Arrhythmia Database.")
    parser.add_argument("records", nargs="*", help="Record IDs (default: all 48 records)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    downloaded = download_records(args.records or ALL_RECORDS, args.data_dir, args.overwrite)
    logger.info("Done. Downloaded %d record(s).", len(downloaded))


if __name__ == "__main__":
    main()
