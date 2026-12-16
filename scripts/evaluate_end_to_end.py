"""End-to-end evaluation on DS2: our own R-peak detection, then classification.

The published protocol (``train_classifier.py``) classifies the cardiologists'
beat positions. Here the model sees only Pan-Tompkins detections, as in the
dashboard, so missed beats count against sensitivity and extra detections
against positive predictivity (AAMI EC57). Both settings use the same
scoring, so the difference is the cost of detection.

Outputs:
    results/end_to_end_ds2.csv            per-class metrics, both beat sources
    results/end_to_end_ds2_records.csv    per-record detection and S/V results

Run ``scripts/train_classifier.py`` first (it saves the DS1-trained model).

Usage:
    python scripts/evaluate_end_to_end.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ecg_analysis.config import DS2_TEST
from ecg_analysis.data import load_record
from ecg_analysis.pipeline import (
    ModelBundle,
    analyze_record,
    end_to_end_confusion,
    end_to_end_metrics,
)

OUT = Path("results")


def main() -> None:
    bundle = ModelBundle.load()
    totals: dict[str, pd.DataFrame] = {}
    records = []
    for name in DS2_TEST:
        rec = load_record(name)
        for source in ("annotated", "detected"):
            confusion = end_to_end_confusion(analyze_record(rec, bundle, source))
            totals[source] = totals[source] + confusion if source in totals else confusion
            m = end_to_end_metrics(confusion)
            records.append(
                {
                    "record": name,
                    "beat_source": source,
                    "missed": int(m["missed"].sum()),
                    "extra": int(confusion.loc["none"].sum()),
                    **{f"{c}_{k}": m.loc[c, k] for c in ("S", "V") for k in ("beats", "f1")},
                }
            )
        print(f"{name}: done", flush=True)

    rows = []
    for source, confusion in totals.items():
        m = end_to_end_metrics(confusion).reset_index()
        m.insert(0, "beat_source", source)
        m["extra_detections"] = int(confusion.loc["none"].sum())
        m["macro_f1"] = m["f1"].mean()
        rows.append(m)
        confusion.to_csv(OUT / f"end_to_end_ds2_confusion_{source}.csv")
        print(f"\n{source} beats: macro F1 {m['f1'].mean():.3f}")
        print(confusion.to_string())
    pd.concat(rows).to_csv(OUT / "end_to_end_ds2.csv", index=False, float_format="%.4f")
    pd.DataFrame(records).to_csv(
        OUT / "end_to_end_ds2_records.csv", index=False, float_format="%.4f"
    )


if __name__ == "__main__":
    main()
