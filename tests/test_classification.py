from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ecg_analysis.classification import (
    ABSOLUTE_RR,
    CLASSES,
    ClassificationReport,
    cross_validate_by_patient,
    design_matrix,
    load_feature_table,
    make_model,
    patient_normalize,
    reference_beats,
    split_xy,
)


def _toy_table(n_records: int = 6, beats: int = 200, seed: int = 0) -> pd.DataFrame:
    """Feature table where class is recoverable from prematurity and template correlation."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_records):
        base_rr = rng.uniform(0.6, 1.2)  # patient-specific heart rate
        labels = rng.choice(list(CLASSES), size=beats, p=[0.7, 0.1, 0.15, 0.05])
        for lab in labels:
            premature = lab in ("S", "V")
            wide = lab in ("V", "F")
            pre = base_rr * (0.7 if premature else 1.0) * rng.normal(1, 0.03)
            rows.append(
                {
                    "split": "DS1",
                    "record": f"r{r}",
                    "sample": 0,
                    "symbol": lab,
                    "label": lab,
                    "pre_rr": pre,
                    "post_rr": base_rr * (1.3 if lab == "V" else 1.0),
                    "local_rr": base_rr,
                    "global_rr": base_rr,
                    "pre_rr_ratio": pre / base_rr,
                    "qrs_width": (0.12 if wide else 0.07) + rng.normal(0, 0.005),
                    "template_corr": (0.5 if lab == "V" else 0.8 if lab == "F" else 0.98)
                    + rng.normal(0, 0.02),
                }
            )
    return pd.DataFrame(rows)


class TestReport:
    def test_metrics_from_confusion(self):
        y_true = ["N"] * 8 + ["S"] * 2 + ["V"] * 4 + ["F"] * 1
        y_pred = ["N"] * 7 + ["S"] + ["S", "N"] + ["V"] * 3 + ["N"] + ["V"]
        r = ClassificationReport.from_predictions(y_true, y_pred)
        pc = r.per_class()
        assert r.n == 15
        assert r.accuracy == pytest.approx(11 / 15)
        assert pc.loc["N", "sensitivity"] == pytest.approx(7 / 8)
        assert pc.loc["N", "positive_predictivity"] == pytest.approx(7 / 9)
        assert pc.loc["S", "sensitivity"] == pytest.approx(0.5)
        assert pc.loc["S", "positive_predictivity"] == pytest.approx(0.5)
        assert pc.loc["V", "positive_predictivity"] == pytest.approx(3 / 4)
        assert pc.loc["F", "sensitivity"] == 0.0
        assert pc.loc["S", "false_positive_rate"] == pytest.approx(1 / 13)

    def test_pooling(self):
        a = ClassificationReport.from_predictions(["N", "S"], ["N", "N"])
        b = ClassificationReport.from_predictions(["S", "V"], ["S", "V"])
        total = a + b
        assert total.n == 4
        assert total.confusion_frame().loc["S", "S"] == 1

    def test_empty_class_gives_nan_not_error(self):
        r = ClassificationReport.from_predictions(["N", "N"], ["N", "N"])
        assert np.isnan(r.per_class().loc["S", "sensitivity"])


class TestFeatureSets:
    def test_patient_normalize_centres_each_record(self):
        x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]})
        g = np.array(["x", "x", "x", "y", "y", "y"])
        out = patient_normalize(x, g)
        assert list(out.columns) == ["a_pn"]
        np.testing.assert_allclose(out["a_pn"], [-1, 0, 1, -1, 0, 1])

    def test_constant_feature_is_only_centred(self):
        out = patient_normalize(pd.DataFrame({"a": [5.0, 5.0]}), np.array(["x", "x"]))
        np.testing.assert_allclose(out["a_pn"], 0.0)

    def test_reference_beats_are_the_non_premature_half(self):
        pre_rr = pd.Series([0.6, 0.6, 0.6, 1.0, 1.0, 1.0])
        groups = np.array(["x"] * 6)
        np.testing.assert_array_equal(
            reference_beats(pre_rr, groups), [False, False, False, True, True, True]
        )

    def test_reference_normalisation_ignores_ectopic_majority(self):
        # 6 ectopic beats (value 5) outnumber 4 normal beats (value 1). Normalising
        # over all beats centres on the ectopic value; over the reference beats,
        # on the normal one.
        x = pd.DataFrame({"a": [5.0] * 6 + [1.0] * 4})
        groups = np.array(["x"] * 10)
        reference = np.array([False] * 6 + [True] * 4)
        all_beats = patient_normalize(x, groups)["a_pn"].to_numpy()
        ref_based = patient_normalize(x, groups, reference)["a_pn"].to_numpy()
        np.testing.assert_allclose(all_beats[:6], 0.0)
        np.testing.assert_allclose(ref_based[6:], 0.0)
        assert np.all(ref_based[:6] > 0)

    @pytest.mark.parametrize("feature_set", ["patient_relative", "reference_relative"])
    def test_relative_sets_share_columns(self, feature_set):
        table = _toy_table()
        assert list(design_matrix(table, feature_set).columns) == list(
            design_matrix(table, "patient_relative").columns
        )

    def test_patient_relative_drops_absolute_rr(self):
        table = _toy_table()
        raw = design_matrix(table, "raw")
        rel = design_matrix(table, "patient_relative")
        assert set(ABSOLUTE_RR) <= set(raw.columns)
        assert not set(ABSOLUTE_RR) & set(rel.columns)
        assert {f"{c}_rel" for c in ABSOLUTE_RR} <= set(rel.columns)
        assert np.isfinite(rel.to_numpy()).all()

    def test_metadata_never_used_as_feature(self):
        X, _, _ = split_xy(_toy_table())
        assert not {"split", "record", "sample", "symbol", "label"} & set(X.columns)

    def test_unknown_feature_set(self):
        with pytest.raises(ValueError):
            design_matrix(_toy_table(), "bogus")


@pytest.mark.parametrize("model_name", ["logreg", "hgb"])
def test_models_learn_separable_classes(model_name):
    X, y, g = split_xy(_toy_table())
    report = cross_validate_by_patient(make_model(model_name), X, y, g, n_splits=3)
    assert report.n == len(y)  # every beat predicted exactly once
    assert report.per_class().loc["V", "sensitivity"] > 0.9


def test_cross_validation_keeps_patients_apart(monkeypatch):
    """No record may appear in both the training and the test fold."""
    X, y, g = split_xy(_toy_table())
    seen = []

    class Spy:
        def fit(self, X_fit, y_fit):
            seen.append(set(g[X_fit.index]))
            return self

        def predict(self, X_pred):
            assert not seen[-1] & set(g[X_pred.index])
            return np.array(["N"] * len(X_pred))

    monkeypatch.setattr("ecg_analysis.classification.clone", lambda m: Spy())
    cross_validate_by_patient(Spy(), X, y, g, n_splits=3)
    assert len(seen) == 3


def test_unknown_model():
    with pytest.raises(ValueError):
        make_model("svm")


def test_load_feature_table_filters_q(tmp_path):
    path = tmp_path / "features.csv"
    _toy_table().assign(label=["Q"] + ["N"] * 1199).to_csv(path, index=False)
    table = load_feature_table(path)
    assert set(table["label"]) <= set(CLASSES)
    assert len(table) == 1199


def test_cross_validation_with_extra_training_data(monkeypatch):
    """Extra data joins every training fold but is never scored."""
    X, y, g = split_xy(_toy_table())
    Xe, ye, _ = split_xy(_toy_table(n_records=3, seed=1))
    sizes = []

    class Spy:
        def fit(self, X_fit, y_fit):
            sizes.append(len(y_fit))
            return self

        def predict(self, X_pred):
            return np.full(len(X_pred), "N")

    monkeypatch.setattr("ecg_analysis.classification.clone", lambda m: m)
    report = cross_validate_by_patient(Spy(), X, y, g, n_splits=3, extra_X=Xe, extra_y=ye)
    assert report.n == len(y)
    assert sum(sizes) == 2 * len(y) + 3 * len(ye)
    with pytest.raises(ValueError, match="together"):
        cross_validate_by_patient(Spy(), X, y, g, extra_X=Xe)
