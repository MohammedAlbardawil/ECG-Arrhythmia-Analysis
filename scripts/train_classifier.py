"""Train and evaluate heartbeat classifiers with the inter-patient DS1/DS2 protocol.

1. Patient-grouped 5-fold cross-validation on DS1 for each configuration
   (used for model selection).
2. Each configuration is trained on all of DS1 and evaluated once on DS2.

Outputs:
    results/classification_metrics.csv     per-class metrics, every configuration
    results/confusion_<config>.csv         DS2 confusion matrices
    models/<config>.joblib                 trained models (git-ignored)

Run scripts/build_features.py first.

Usage:
    python scripts/train_classifier.py [--configs hgb_reference_relative ...]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd

from ecg_analysis.classification import (
    ClassificationReport,
    cross_validate_by_patient,
    load_feature_table,
    make_model,
    split_xy,
)

CONFIGS = {  # name: (model, feature set)
    "logreg_patient_relative": ("logreg", "patient_relative"),
    "hgb_raw": ("hgb", "raw"),
    "hgb_patient_relative": ("hgb", "patient_relative"),
    "logreg_reference_relative": ("logreg", "reference_relative"),
    "hgb_reference_relative": ("hgb", "reference_relative"),
}


def _rows(config: str, stage: str, report: ClassificationReport) -> pd.DataFrame:
    frame = report.per_class().reset_index()
    frame.insert(0, "stage", stage)
    frame.insert(0, "config", config)
    frame["accuracy"] = report.accuracy
    frame["macro_f1"] = report.macro_f1
    return frame


def _summary(report: ClassificationReport) -> str:
    pc = 100 * report.per_class()
    parts = [
        f"{c}: Se {pc.loc[c, 'sensitivity']:5.1f} +P {pc.loc[c, 'positive_predictivity']:5.1f}"
        for c in pc.index
    ]
    head = f"acc {100 * report.accuracy:5.1f}  macro-F1 {report.macro_f1:.3f}"
    return head + " | " + " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--features", type=Path, default=Path("data/features/mitdb_features.csv.gz")
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=list(CONFIGS),
        default=list(CONFIGS),
        help="Configurations to run (default: all)",
    )
    args = parser.parse_args()

    table = load_feature_table(args.features)
    train, test = table[table["split"] == "DS1"], table[table["split"] == "DS2"]
    args.results.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)

    rows = []
    for config in args.configs:
        model_name, feature_set = CONFIGS[config]
        start = time.perf_counter()
        X_train, y_train, g_train = split_xy(train, feature_set)
        X_test, y_test, _ = split_xy(test, feature_set)

        cv = cross_validate_by_patient(make_model(model_name), X_train, y_train, g_train)
        model = make_model(model_name).fit(X_train, y_train)
        held_out = ClassificationReport.from_predictions(y_test, model.predict(X_test))

        rows += [_rows(config, "DS1 cross-validation", cv), _rows(config, "DS2 test", held_out)]
        held_out.confusion_frame().to_csv(args.results / f"confusion_{config}.csv")
        joblib.dump(
            {"model": model, "feature_set": feature_set, "columns": list(X_train.columns)},
            args.models / f"{config}.joblib",
        )

        print(f"\n{config}  ({time.perf_counter() - start:.0f}s)")
        print(f"  DS1 CV   {_summary(cv)}")
        print(f"  DS2 test {_summary(held_out)}")

    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(args.results / "classification_metrics.csv", index=False, float_format="%.4f")
    print(f"\nMetrics written to {args.results / 'classification_metrics.csv'}")


if __name__ == "__main__":
    main()
