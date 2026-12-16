"""Does a second-stage model that sees neighbouring beats help S-beat detection?

Stage 1 is the default model. Stage 2 gets the beat's own features plus stage 1's
class probabilities and relative RR interval for the K beats before and after it
(within the same record). Stage-2 training probabilities are out-of-fold
(inner patient-grouped 5-fold CV), so no patient's labels leak into its own context.

Pre-registered rule, as for every S-beat attempt: patient-grouped 5-fold CV on
DS1; adopt if macro F1 rises by at least 0.01 and V F1 drops by no more than 0.02.
Result (K = 3): macro F1 0.631 -> 0.569, not adopted. Takes about 15 minutes.

Run ``scripts/build_features.py`` first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ecg_analysis.classification import (
    CLASSES,
    DEFAULT_FEATURE_SET,
    ClassificationReport,
    load_feature_table,
    make_model,
    split_xy,
)

K = 3
FEATURES = Path("data/features/mitdb_features.csv.gz")


def ordered_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Class probabilities in CLASSES order (scikit-learn sorts classes alphabetically)."""
    columns = [list(model.classes_).index(c) for c in CLASSES]
    return model.predict_proba(X)[:, columns]


def out_of_fold_proba(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    proba = np.zeros((len(y), len(CLASSES)))
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        model = make_model("hgb").fit(X.iloc[train], y[train])
        proba[test] = ordered_proba(model, X.iloc[test])
    return proba


def with_context(X: pd.DataFrame, proba: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Append neighbours' stage-1 probabilities and relative RR (NaN past record edges)."""
    own = pd.DataFrame(proba, columns=[f"p_{c}" for c in CLASSES], index=X.index)
    own["rr"] = X["pre_rr_rel"].to_numpy()
    by_record = own.groupby(groups)
    parts = [own.drop(columns="rr").add_suffix("_0")]
    for k in range(1, K + 1):
        parts += [by_record.shift(k).add_suffix(f"_m{k}"), by_record.shift(-k).add_suffix(f"_p{k}")]
    context = pd.concat(parts, axis=1)
    neighbours_s = [c for c in context if c.startswith("p_S_") and not c.endswith("_0")]
    context["ctx_S_mean"] = context[neighbours_s].mean(axis=1)
    return pd.concat([X, context], axis=1)


def main() -> None:
    table = load_feature_table(FEATURES)
    ds1 = table[table["split"] == "DS1"].reset_index(drop=True)  # beats in time order per record
    X, y, groups = split_xy(ds1, DEFAULT_FEATURE_SET)

    totals: dict[str, ClassificationReport] = {}
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        X_tr, y_tr, g_tr = X.iloc[train], y[train], groups[train]
        stage1 = make_model("hgb").fit(X_tr, y_tr)
        stage2 = make_model("hgb").fit(
            with_context(X_tr, out_of_fold_proba(X_tr, y_tr, g_tr), g_tr), y_tr
        )
        X_te = X.iloc[test]
        X_te_ctx = with_context(X_te, ordered_proba(stage1, X_te), groups[test])
        for name, pred in (
            ("stage 1", stage1.predict(X_te)),
            ("context", stage2.predict(X_te_ctx)),
        ):
            report = ClassificationReport.from_predictions(y[test], pred)
            totals[name] = totals[name] + report if name in totals else report
        print(f"fold {fold + 1}/5 done", flush=True)

    for name, report in totals.items():
        f1 = report.per_class()["f1"]
        print(
            f"{name:8s} macro F1 {report.macro_f1:.3f}  "
            + "  ".join(f"{c} {f1[c]:.3f}" for c in f1.index)
        )
    gain = totals["context"].macro_f1 - totals["stage 1"].macro_f1
    v_drop = (
        totals["stage 1"].per_class().loc["V", "f1"] - totals["context"].per_class().loc["V", "f1"]
    )
    print(f"adopt: {gain >= 0.01 and v_drop <= 0.02}")


if __name__ == "__main__":
    main()
