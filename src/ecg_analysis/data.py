"""Download and load MIT-BIH Arrhythmia Database records."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import wfdb
from scipy import signal as sps

from ecg_analysis.config import (
    AAMI_CLASSES,
    DATA_ROOT,
    DATABASES,
    MITBIH_TO_AAMI,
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


def _data_dir(data_dir: Path | str | None, database: str) -> Path:
    if database not in DATABASES:
        raise ValueError(f"Unknown database {database!r}; expected one of {sorted(DATABASES)}")
    return Path(data_dir) if data_dir is not None else DATA_ROOT / database


def record_is_downloaded(
    record: str, data_dir: Path | str | None = None, database: str = "mitdb"
) -> bool:
    data_dir = _data_dir(data_dir, database)
    return all((Path(data_dir) / f"{record}{suffix}").exists() for suffix in _RECORD_SUFFIXES)


def download_records(
    records: Iterable[str] | None = None,
    data_dir: Path | str | None = None,
    overwrite: bool = False,
    database: str = "mitdb",
) -> list[str]:
    """Download records from PhysioNet, skipping any already present.

    ``records`` defaults to every record of ``database``; ``data_dir`` to
    ``data/<database>``. Returns the list of records that were downloaded.
    """
    data_dir = _data_dir(data_dir, database)
    db = DATABASES[database]
    records = list(db.records if records is None else records)
    data_dir.mkdir(parents=True, exist_ok=True)
    unknown = sorted(set(records) - set(db.records))
    if unknown:
        raise ValueError(f"Unknown {database} record(s): {', '.join(unknown)}")

    missing = [r for r in records if overwrite or not record_is_downloaded(r, data_dir)]
    if not missing:
        logger.info("All requested records already present in %s", data_dir)
        return []

    logger.info("Downloading %d record(s) to %s", len(missing), data_dir)
    wfdb.download_records(
        database,
        data_dir,
        records=list(missing),
        annotators=["atr"],
        keep_subdirs=False,
        overwrite=overwrite,
    )
    return missing


def _resample(
    signal: np.ndarray, samples: np.ndarray, intervals: np.ndarray, fs: float, target_fs: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Polyphase-resample a signal and rescale annotation sample indices to match."""
    ratio = Fraction(target_fs / fs).limit_denominator(1000)
    out = sps.resample_poly(signal, ratio.numerator, ratio.denominator)
    scale = target_fs / fs
    samples = np.clip(np.round(samples * scale).astype(np.int64), 0, len(out) - 1)
    intervals = np.clip(np.round(intervals * scale).astype(np.int64), 0, len(out))
    return out, samples, intervals


def load_record(
    record: str,
    data_dir: Path | str | None = None,
    lead: str | None = None,
    download: bool = True,
    sampto: int | None = None,
    database: str = "mitdb",
    target_fs: float | None = None,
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
        Directory containing (or to receive) the WFDB files. Defaults to
        ``data/<database>``.
    lead:
        Lead name to extract; defaults to the database's lead (MLII for mitdb,
        ECG1 for svdb). MLII is present in 46 of the 48 MIT-BIH records;
        records 102 and 104 lack it (their first lead is V5).
    download:
        Fetch the record from PhysioNet if it is not on disk.
    sampto:
        Optional last sample to read (at the file's own rate), for an excerpt.
    database:
        PhysioNet database: ``"mitdb"`` or ``"svdb"``.
    target_fs:
        If given and different from the file's rate, the signal is resampled
        to it and all annotation positions are rescaled. Features assume
        360 Hz-equivalent windows, so SVDB (128 Hz) is loaded at 360 Hz.
    """
    data_dir = _data_dir(data_dir, database)
    lead = lead or DATABASES[database].default_lead
    if not record_is_downloaded(record, data_dir):
        if not download:
            raise FileNotFoundError(f"Record {record} not found in {data_dir}")
        download_records([record], data_dir, database=database)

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
    fs = float(meta.fs)
    vf = _vf_intervals(symbols, samples, len(signal))
    if target_fs is not None and target_fs != fs:
        signal, samples, vf = _resample(signal, samples, vf, fs, target_fs)
        fs = float(target_fs)

    return ECGRecord(
        name=record,
        signal=signal,
        fs=fs,
        lead=lead,
        beat_samples=samples[is_beat],
        beat_symbols=symbols[is_beat],
        vf_intervals=vf,
        metadata={
            "units": meta.signals[0].units,
            "comments": list(meta.comments),
            "database": database,
            "original_fs": float(meta.fs),
        },
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point: download PhysioNet records."""
    parser = argparse.ArgumentParser(description="Download MIT-BIH databases from PhysioNet.")
    parser.add_argument("records", nargs="*", help="Record IDs (default: all of the database)")
    parser.add_argument("--database", choices=sorted(DATABASES), default="mitdb")
    parser.add_argument("--data-dir", type=Path, default=None, help="Default: data/<database>")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    downloaded = download_records(
        args.records or None, args.data_dir, args.overwrite, database=args.database
    )
    logger.info("Done. Downloaded %d record(s).", len(downloaded))


if __name__ == "__main__":
    main()
