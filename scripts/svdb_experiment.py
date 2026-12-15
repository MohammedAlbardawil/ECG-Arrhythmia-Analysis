"""Does extra training data from the MIT-BIH Supraventricular Arrhythmia Database help?

Pre-registered rule: patient-grouped 5-fold CV on DS1 with the default model,
once with DS1 alone and once with all of SVDB added to every training fold
(only DS1 patients are scored). SVDB is adopted if macro F1 rises by at least
0.01 and V F1 drops by no more than 0.02.

Run ``scripts/build_features.py`` and ``scripts/build_features.py --database svdb``
first. Writes results/svdb_experiment.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ecg_analysis.classification import (
    DEFAULT_FEATURE_SET,
    cross_validate_by_patient,
    load_feature_table,
    make_model,
    split_xy,
)

FEATURES = Path("data/features")
OUT = Path("results/svdb_experiment.csv")


def main() -> None:
    mitdb = load_feature_table(FEATURES / "mitdb_features.csv.gz")
    svdb = load_feature_table(FEATURES / "svdb_features.csv.gz")
    X, y, groups = split_xy(mitdb[mitdb["split"] == "DS1"], DEFAULT_FEATURE_SET)
    X_extra, y_extra, _ = split_xy(svdb, DEFAULT_FEATURE_SET)

    rows = []
    for name, extra in (("DS1", (None, None)), ("DS1 + SVDB", (X_extra, y_extra))):
        report = cross_validate_by_patient(
            make_model("hgb"), X, y, groups, extra_X=extra[0], extra_y=extra[1]
        )
        frame = report.per_class().reset_index()
        frame.insert(0, "training_data", name)
        frame["macro_f1"] = report.macro_f1
        rows.append(frame)
        print(f"{name:11s} macro F1 {report.macro_f1:.3f}")
    table = pd.concat(rows, ignore_index=True)

    f1 = table.pivot(index="training_data", columns="class", values="f1")
    macro = table.groupby("training_data")["macro_f1"].first()
    gain = macro["DS1 + SVDB"] - macro["DS1"]
    v_drop = f1.loc["DS1", "V"] - f1.loc["DS1 + SVDB", "V"]
    adopt = gain >= 0.01 and v_drop <= 0.02
    print(f"macro F1 change {gain:+.3f}, V F1 change {-v_drop:+.3f} -> adopt: {adopt}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
