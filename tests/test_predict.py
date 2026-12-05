"""Tests for bluecarbon.predict on a small synthetic table."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from bluecarbon import predict

FEATURES = ["salinity", "mud_fraction", "vegetation"]


def make_data(n_sites: int = 8, per_site: int = 12, seed: int = 0) -> pd.DataFrame:
    """Synthetic table in which the target depends on mud fraction and vegetation."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sites):
        vegetation = ["mangrove", "marsh"][s % 2]
        for _ in range(per_site):
            mud = rng.uniform(0.0, 1.0)
            salinity = rng.uniform(10.0, 35.0)
            density = 0.01 + 0.03 * mud + (0.01 if vegetation == "mangrove" else 0.0)
            rows.append({"site": f"S{s}", "vegetation": vegetation, "salinity": salinity,
                         "mud_fraction": mud, "density": density + rng.normal(0.0, 0.001)})
    return pd.DataFrame(rows)


class TestCrossValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = make_data()
        cls.result = predict.cross_validate_grouped(
            cls.data, target="density", group="site", features=FEATURES,
            model="rf", n_splits=4, n_estimators=40, n_repeats=3, random_state=0)

    def test_fold_table(self) -> None:
        folds = self.result.folds
        self.assertEqual(len(folds), 4)
        self.assertEqual(int(folds["n_test"].sum()), len(self.data))
        self.assertTrue((folds["n_train"] + folds["n_test"] == len(self.data)).all())
        self.assertEqual(int(folds["n_test_groups"].sum()), 8)

    def test_groups_never_straddle_train_and_test(self) -> None:
        groups = self.data["site"].to_numpy()
        for train_idx, test_idx in GroupKFold(n_splits=4).split(self.data, groups=groups):
            self.assertFalse(set(groups[train_idx]) & set(groups[test_idx]))

    def test_metrics_recover_known_signal(self) -> None:
        summary = self.result.summary
        self.assertGreater(summary["r2_pooled"], 0.8)
        self.assertLess(summary["mae_pooled"], summary["rmse_pooled"] + 1e-12)
        self.assertGreater(summary["rmse_pooled"], 0.0)
        for key in ("r2_fold_mean", "r2_fold_sd", "rmse_fold_mean", "mae_fold_mean"):
            self.assertIn(key, summary)

    def test_out_of_fold_predictions_complete(self) -> None:
        oof = self.result.out_of_fold
        self.assertEqual(len(oof), len(self.data))
        self.assertFalse(oof.isna().any())
        metrics = predict.regression_metrics(self.data["density"].to_numpy(), oof.to_numpy())
        self.assertAlmostEqual(metrics["r2"], self.result.summary["r2_pooled"])

    def test_permutation_importance_ranks_irrelevant_feature_last(self) -> None:
        importance = self.result.importance
        self.assertEqual(set(importance["feature"]), set(FEATURES))
        self.assertEqual(importance["feature"].iloc[-1], "salinity")
        self.assertEqual(importance["feature"].iloc[0], "mud_fraction")

    def test_group_column_not_used_as_feature_by_default(self) -> None:
        result = predict.cross_validate_grouped(
            self.data, target="density", group="site", model="gb",
            n_splits=2, n_estimators=20, n_repeats=1)
        self.assertNotIn("site", result.summary["features"])
        self.assertEqual(set(result.summary["features"]), set(FEATURES))

    def test_reproducible_with_same_seed(self) -> None:
        again = predict.cross_validate_grouped(
            self.data, target="density", group="site", features=FEATURES,
            model="rf", n_splits=4, n_estimators=40, n_repeats=3, random_state=0)
        pd.testing.assert_frame_equal(again.folds, self.result.folds)

    def test_hand_computed_metrics(self) -> None:
        # errors 1, -1, 2, 0: RMSE = sqrt(6/4), MAE = 1; SS_tot of 1,2,3,4 about 2.5 is 5
        metrics = predict.regression_metrics(np.array([1.0, 2.0, 3.0, 4.0]),
                                             np.array([2.0, 1.0, 5.0, 4.0]))
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(1.5))
        self.assertAlmostEqual(metrics["mae"], 1.0)
        self.assertAlmostEqual(metrics["r2"], 1.0 - 6.0 / 5.0)


class TestTrainSaveLoadPredict(unittest.TestCase):
    def setUp(self) -> None:
        self.data = make_data()

    def test_save_load_round_trip(self) -> None:
        for model in predict.MODELS:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                bundle = predict.train(self.data, target="density", features=FEATURES,
                                       model=model, n_estimators=30)
                path = Path(tmp) / "model.joblib"
                predict.save_model(bundle, path)
                loaded = predict.load_model(path)
                new = make_data(n_sites=2, per_site=5, seed=99).drop(columns="density")
                np.testing.assert_array_equal(predict.predict(bundle, new),
                                              predict.predict(loaded, new))
                self.assertEqual(loaded["target"], "density")
                self.assertEqual(loaded["model"], model)

    def test_predictions_track_target(self) -> None:
        bundle = predict.train(self.data, target="density", features=FEATURES, n_estimators=30)
        new = make_data(n_sites=4, per_site=10, seed=7)
        predicted = predict.predict(bundle, new)
        self.assertEqual(predicted.shape, (40,))
        self.assertGreater(np.corrcoef(predicted, new["density"])[0, 1], 0.9)

    def test_unseen_category_is_accepted(self) -> None:
        bundle = predict.train(self.data, target="density", features=FEATURES, n_estimators=10)
        new = pd.DataFrame({"salinity": [20.0], "mud_fraction": [0.5], "vegetation": ["seagrass"]})
        self.assertTrue(np.isfinite(predict.predict(bundle, new)).all())

    def test_feature_types(self) -> None:
        numeric, categorical = predict.split_feature_types(self.data, FEATURES)
        self.assertEqual(numeric, ["salinity", "mud_fraction"])
        self.assertEqual(categorical, ["vegetation"])


class TestValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.data = make_data(n_sites=4, per_site=5)

    def test_errors(self) -> None:
        d = self.data
        with self.assertRaisesRegex(ValueError, "Target column"):
            predict.train(d, target="carbon", features=FEATURES)
        with self.assertRaisesRegex(ValueError, "not found"):
            predict.train(d, target="density", features=["salinity", "ph"])
        with self.assertRaisesRegex(ValueError, "model must be"):
            predict.train(d, target="density", features=FEATURES, model="xgb")
        with self.assertRaisesRegex(ValueError, "cannot also be a feature"):
            predict.train(d, target="density", features=["density"])
        with self.assertRaisesRegex(ValueError, "exceeds the number of groups"):
            predict.cross_validate_grouped(d, "density", "site", FEATURES, n_splits=5)
        with self.assertRaisesRegex(ValueError, "Group column"):
            predict.cross_validate_grouped(d, "density", "station", FEATURES)
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            predict.train(d, target="vegetation", features=["salinity"])

    def test_missing_values_rejected(self) -> None:
        d = self.data.copy()
        d.loc[0, "salinity"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing values"):
            predict.train(d, target="density", features=FEATURES)
        d = self.data.copy()
        d.loc[0, "density"] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            predict.train(d, target="density", features=FEATURES)

    def test_predict_needs_training_columns(self) -> None:
        bundle = predict.train(self.data, target="density", features=FEATURES, n_estimators=10)
        with self.assertRaisesRegex(ValueError, "missing feature column"):
            predict.predict(bundle, self.data.drop(columns="mud_fraction"))
        with self.assertRaisesRegex(ValueError, "model bundle"):
            predict.predict({"pipeline": None}, self.data)


if __name__ == "__main__":
    unittest.main()
