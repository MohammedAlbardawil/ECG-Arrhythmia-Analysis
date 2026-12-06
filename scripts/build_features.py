"""Build the beat-level feature table for the inter-patient DS1/DS2 split.

Uses the reference beat annotations as beat locations (the standard setting for
comparing heartbeat classifiers). Writes one compressed CSV with a ``split``
column ("DS1" = train, "DS2" = test).

Usage:
    python scripts/build_features.py [--out data/features/mitdb_features.csv.gz]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from ecg_analysis.config import DS1_TRAIN, DS2_TEST
from ecg_analysis.data import load_record
from ecg_analysis.features import feature_columns, record_features

DEFAULT_OUT = Path("data/features/mitdb_features.csv.gz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    start = time.perf_counter()
    tables = []
    for split, records in (("DS1", DS1_TRAIN), ("DS2", DS2_TEST)):
        for record in records:
            table = record_features(load_record(record))
            table.insert(0, "split", split)
            tables.append(table)
            print(f"{split} {record}: {len(table)} beats")
    full = pd.concat(tables, ignore_index=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(args.out, index=False, float_format="%.6g")

    counts = full.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(f"\n{len(full)} beats x {len(feature_columns(full)) - 1} features")
    print(counts.to_string())
    print(f"Saved {args.out} in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
