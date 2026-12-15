"""Build the beat-level feature table for the inter-patient DS1/DS2 split.

Uses the reference beat annotations as beat locations (the standard setting for
comparing heartbeat classifiers). Writes one compressed CSV with a ``split``
column ("DS1" = train, "DS2" = test).

With ``--database svdb`` it builds the table for the MIT-BIH Supraventricular
Arrhythmia Database instead (split "SVDB", extra training data). Its 128 Hz
records are resampled to 360 Hz first so the beat windows match MIT-BIH.

Usage:
    python scripts/build_features.py [--database mitdb|svdb] [--out PATH]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from ecg_analysis.config import DS1_TRAIN, DS2_TEST, SAMPLING_RATE_HZ, SVDB_RECORDS
from ecg_analysis.data import load_record
from ecg_analysis.features import feature_columns, record_features

FEATURE_DIR = Path("data/features")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", choices=["mitdb", "svdb"], default="mitdb")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or FEATURE_DIR / f"{args.database}_features.csv.gz"

    if args.database == "mitdb":
        splits = (("DS1", DS1_TRAIN), ("DS2", DS2_TEST))
    else:
        splits = (("SVDB", SVDB_RECORDS),)

    start = time.perf_counter()
    tables = []
    for split, records in splits:
        for record in records:
            rec = load_record(record, database=args.database, target_fs=SAMPLING_RATE_HZ)
            table = record_features(rec)
            table.insert(0, "split", split)
            tables.append(table)
            print(f"{split} {record}: {len(table)} beats")
    full = pd.concat(tables, ignore_index=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out, index=False, float_format="%.6g")

    counts = full.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(f"\n{len(full)} beats x {len(feature_columns(full)) - 1} features")
    print(counts.to_string())
    print(f"Saved {out} in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
