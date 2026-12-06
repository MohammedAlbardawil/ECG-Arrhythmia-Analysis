"""Evaluate the Pan-Tompkins detector on every MIT-BIH record.

Writes per-record results to ``results/detection_mitdb.csv`` and prints gross
totals. Scoring follows AAMI EC57: 150 ms match window, ventricular flutter
episodes excluded. Lead MLII is used, or V5 for records 102 and 104.

Usage:
    python scripts/evaluate_detection.py
"""

from __future__ import annotations

import argparse
from functools import reduce
from operator import add
from pathlib import Path

import pandas as pd

from ecg_analysis.config import ALL_RECORDS, PACED_RECORDS
from ecg_analysis.data import load_record
from ecg_analysis.detection import pan_tompkins
from ecg_analysis.evaluation import DetectionMetrics, evaluate_detection

NO_MLII = {"102", "104"}


def summarize(name: str, metrics: list[DetectionMetrics]) -> dict:
    total = reduce(add, metrics)
    return {
        "set": name,
        "records": len(metrics),
        "beats": total.tp + total.fn,
        "tp": total.tp,
        "fp": total.fp,
        "fn": total.fn,
        "sensitivity_%": 100 * total.sensitivity,
        "positive_predictivity_%": 100 * total.positive_predictivity,
        "error_rate_%": 100 * total.error_rate,
        "mean_abs_error_ms": total.mean_abs_error_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/detection_mitdb.csv"))
    args = parser.parse_args()

    metrics: dict[str, DetectionMetrics] = {}
    for record in ALL_RECORDS:
        rec = load_record(record, lead="V5" if record in NO_MLII else "MLII")
        detected = pan_tompkins(rec.signal, rec.fs).r_peaks
        metrics[record] = evaluate_detection(
            rec.beat_samples, detected, rec.fs, exclude_intervals=rec.vf_intervals
        )
        m = metrics[record]
        print(
            f"{record}: Se {100 * m.sensitivity:6.2f}%  +P {100 * m.positive_predictivity:6.2f}%"
            f"  (FP {m.fp}, FN {m.fn})"
        )

    per_record = pd.DataFrame(
        [
            {"record": r, "lead": "V5" if r in NO_MLII else "MLII", **m.to_dict()}
            for r, m in metrics.items()
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    per_record.to_csv(args.out, index=False, float_format="%.5f")

    summary = pd.DataFrame(
        [
            summarize("All 48 records", list(metrics.values())),
            summarize(
                "Excluding paced",
                [m for r, m in metrics.items() if r not in PACED_RECORDS],
            ),
        ]
    )
    print("\n" + summary.round(2).to_string(index=False))
    print(f"\nPer-record results written to {args.out}")


if __name__ == "__main__":
    main()
