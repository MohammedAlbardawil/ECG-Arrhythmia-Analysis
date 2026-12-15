"""Heartbeat classification into AAMI classes with an inter-patient protocol.

Protocol
--------
* Train on DS1, test on DS2 (de Chazal et al., 2004): no patient contributes
  beats to both sets, so test results estimate performance on unseen patients.
* Model choices are made with cross-validation *within DS1*, grouped by record
  (patient), so the test set is used once, for the final numbers.
* Classes N, S, V, F. Class Q is excluded: DS1 has only 8 Q beats, too few to
  learn or to evaluate.
* Classes are heavily imbalanced (about 50 N beats per S beat in DS1), so
  models use balanced class weights.
* Patient-relative features: absolute RR intervals are dropped (they describe
  the patient's heart rate, not the beat) and every feature is also expressed
  relative to the patient's own distribution (median and IQR over the record).
  This uses no labels but does use the whole recording, as in offline Holter
  analysis. In DS1 cross-validation it raised macro F1 from 0.48 to 0.60.
* Reference beats (default feature set, ``reference_relative``): the
  per-patient median and IQR are taken over the patient's non-premature beats
  only (previous RR at or above the patient's median), not over all beats.
  Normal sinus beats are not premature, so the reference stays normal even
  when ectopic beats are the majority. Chosen by DS1 cross-validation
  (macro F1 0.603 -> 0.631, reference quantile 0.5 out of 0.25 / 0.5 / 0.75).

Metrics follow AAMI EC57 / the heartbeat-classification literature: per-class
sensitivity (Se, recall), positive predictivity (+P, precision) and false
positive rate, from the confusion matrix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ecg_analysis.features import feature_columns

CLASSES: tuple[str, ...] = ("N", "S", "V", "F")
ABSOLUTE_RR = ("pre_rr", "post_rr", "local_rr", "global_rr")
FEATURE_SETS = ("raw", "patient_relative", "reference_relative")
DEFAULT_FEATURE_SET = "reference_relative"
REFERENCE_QUANTILE = 0.5


def load_feature_table(path: Path | str) -> pd.DataFrame:
    """Read the table written by ``scripts/build_features.py``, keeping classes N/S/V/F."""
    table = pd.read_csv(path, dtype={"record": str})
    return table[table["label"].isin(CLASSES)].reset_index(drop=True)


def patient_normalize(
    features: pd.DataFrame, groups: np.ndarray, reference: np.ndarray | None = None
) -> pd.DataFrame:
    """Robust per-patient scaling: ``(x - median) / IQR`` within each group (record).

    Label-free. If ``reference`` (boolean mask) is given, the median and IQR are
    computed over the reference beats of each group only, and applied to all of
    its beats. Features with zero IQR in a record are only centred.
    """
    if reference is None:
        basis = features
    else:
        basis = features.where(pd.Series(np.asarray(reference), index=features.index), axis=0)
    grouped = basis.groupby(groups)
    median = grouped.transform("median")
    iqr = grouped.transform(lambda c: c.quantile(0.75) - c.quantile(0.25))
    return ((features - median) / iqr.where(iqr > 0, 1.0)).add_suffix("_pn")


def reference_beats(
    pre_rr: pd.Series, groups: np.ndarray, quantile: float = REFERENCE_QUANTILE
) -> np.ndarray:
    """Non-premature beats: previous RR at or above the patient's ``quantile`` of RR."""
    threshold = pre_rr.groupby(groups).transform(lambda c: c.quantile(quantile))
    return (pre_rr >= threshold).to_numpy()


def design_matrix(table: pd.DataFrame, feature_set: str = DEFAULT_FEATURE_SET) -> pd.DataFrame:
    """Model inputs for a feature table.

    * ``raw`` - the 38 features from :mod:`ecg_analysis.features`.
    * ``patient_relative`` - raw features without absolute RR intervals, plus
      every raw feature normalised per patient over all beats, plus RR
      intervals divided by the patient's mean RR.
    * ``reference_relative`` - as ``patient_relative``, but normalised against
      the patient's non-premature (reference) beats, with RR intervals divided
      by the reference beats' median RR.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; expected one of {FEATURE_SETS}")
    raw = table[[c for c in feature_columns(table) if c != "split"]]
    if feature_set == "raw":
        return raw
    groups = table["record"].to_numpy()
    if feature_set == "patient_relative":
        reference = None
        rr_scale = raw["pre_rr"].groupby(groups).transform("mean")
    else:
        reference = reference_beats(raw["pre_rr"], groups)
        rr_scale = raw["pre_rr"].where(reference).groupby(groups).transform("median")
    rr_relative = raw[list(ABSOLUTE_RR)].div(rr_scale, axis=0).add_suffix("_rel")
    return pd.concat(
        [
            raw.drop(columns=list(ABSOLUTE_RR)),
            patient_normalize(raw, groups, reference),
            rr_relative,
        ],
        axis=1,
    )


def split_xy(
    table: pd.DataFrame, feature_set: str = DEFAULT_FEATURE_SET
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Model inputs, labels and patient groups (record IDs) of a feature table."""
    return (
        design_matrix(table, feature_set),
        table["label"].to_numpy(),
        table["record"].to_numpy(),
    )


def make_model(name: str, random_state: int = 0) -> Pipeline | ClassifierMixin:
    """Build an untrained model by name.

    * ``logreg`` - standardised features + multinomial logistic regression (baseline).
    * ``hgb`` - histogram gradient boosting. Trees are insensitive to feature
      scale, so no scaler is needed. Regularised (shallow trees, L2, minimum
      leaf size) because generalising to new patients matters more than fitting
      the training patients closely.
    """
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1),
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            class_weight="balanced",
            learning_rate=0.05,
            max_iter=300,
            max_depth=4,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model {name!r}; expected 'logreg' or 'hgb'")


@dataclass(frozen=True)
class ClassificationReport:
    """Confusion matrix (rows: true class, columns: predicted) and derived metrics."""

    confusion: np.ndarray
    classes: tuple[str, ...] = CLASSES

    @classmethod
    def from_predictions(
        cls, y_true: Sequence[str], y_pred: Sequence[str], classes: tuple[str, ...] = CLASSES
    ) -> ClassificationReport:
        return cls(confusion_matrix(y_true, y_pred, labels=list(classes)), classes)

    @property
    def n(self) -> int:
        return int(self.confusion.sum())

    @property
    def accuracy(self) -> float:
        return float(np.trace(self.confusion) / self.n)

    def per_class(self) -> pd.DataFrame:
        cm = self.confusion.astype(float)
        tp = np.diag(cm)
        fn = cm.sum(axis=1) - tp
        fp = cm.sum(axis=0) - tp
        tn = self.n - tp - fn - fp
        with np.errstate(divide="ignore", invalid="ignore"):
            se = tp / (tp + fn)
            ppv = tp / (tp + fp)
            frame = pd.DataFrame(
                {
                    "beats": (tp + fn).astype(int),
                    "sensitivity": se,
                    "positive_predictivity": ppv,
                    "false_positive_rate": fp / (fp + tn),
                    "f1": 2 * se * ppv / (se + ppv),
                },
                index=pd.Index(self.classes, name="class"),
            )
        return frame

    @property
    def macro_f1(self) -> float:
        return float(np.nanmean(self.per_class()["f1"]))

    def confusion_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.confusion,
            index=pd.Index(self.classes, name="true"),
            columns=pd.Index(self.classes, name="predicted"),
        )

    def __add__(self, other: ClassificationReport) -> ClassificationReport:
        return ClassificationReport(self.confusion + other.confusion, self.classes)


def cross_validate_by_patient(
    model: Pipeline | ClassifierMixin,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    extra_X: pd.DataFrame | None = None,
    extra_y: np.ndarray | None = None,
) -> ClassificationReport:
    """Patient-grouped K-fold cross-validation; confusion matrices are pooled over folds.

    ``extra_X``/``extra_y`` (e.g. another database) are added to every training
    fold and never scored, so the result stays comparable with plain CV on X.
    """
    if (extra_X is None) != (extra_y is None):
        raise ValueError("extra_X and extra_y must be given together")
    total: ClassificationReport | None = None
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        X_fit, y_fit = X.iloc[train_idx], y[train_idx]
        if extra_X is not None:
            X_fit = pd.concat([X_fit, extra_X[X.columns]], ignore_index=True)
            y_fit = np.concatenate([y_fit, extra_y])
        fold_model = clone(model).fit(X_fit, y_fit)
        report = ClassificationReport.from_predictions(
            y[test_idx], fold_model.predict(X.iloc[test_idx])
        )
        total = report if total is None else total + report
    assert total is not None
    return total
