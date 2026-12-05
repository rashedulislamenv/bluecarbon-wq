"""Tests for bluecarbon.wqi against hand-computed CCME WQI cases."""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np
import pandas as pd

from bluecarbon import wqi

OBJECTIVES = wqi.parse_objectives(
    {
        "objectives": {
            "do": {"min": 5.0},
            "nitrate": {"max": 2.0},
            "ph": {"min": 6.5, "max": 8.5},
            "turbidity": {"max": 10.0},
        }
    }
)
DATES = ["2025-01-10", "2025-04-10", "2025-07-10", "2025-10-10"]


def wide(do: list[float], nitrate: list[float], ph: list[float], turbidity: list[float],
         station: str = "A") -> pd.DataFrame:
    return pd.DataFrame({"station": station, "date": DATES, "do": do, "nitrate": nitrate,
                         "ph": ph, "turbidity": turbidity})


ALL_PASS = wide([6, 7, 8, 6], [1, 1, 1, 2], [7, 7.5, 8, 8.5], [5, 5, 5, 10])
MIXED = wide([6, 6, 4, 6], [1, 3, 1, 4], [7, 7, 7, 7], [5, 5, 5, 5])


class TestIndex(unittest.TestCase):
    def test_all_pass_gives_100(self) -> None:
        row = wqi.wqi_table(ALL_PASS, OBJECTIVES).loc[0]
        self.assertEqual(row["F1"], 0.0)
        self.assertEqual(row["F2"], 0.0)
        self.assertEqual(row["F3"], 0.0)
        self.assertEqual(row["wqi"], 100.0)
        self.assertEqual(row["category"], "Excellent")
        self.assertTrue(row["meets_minimum_data"])

    def test_hand_computed_mixed_case(self) -> None:
        # 4 variables x 4 samples = 16 tests.
        # do (min 5): 4 fails, excursion 5/4 - 1 = 0.25
        # nitrate (max 2): 3 and 4 fail, excursions 3/2 - 1 = 0.5 and 4/2 - 1 = 1.0
        # F1 = 2/4 x 100 = 50; F2 = 3/16 x 100 = 18.75
        # nse = 1.75/16 = 0.109375; F3 = 0.109375 / (0.00109375 + 0.01) = 9.859155
        # WQI = 100 - sqrt(2500 + 351.5625 + 97.202936) / 1.732 = 100 - 54.302583/1.732
        row = wqi.wqi_table(MIXED, OBJECTIVES).loc[0]
        self.assertEqual(row["n_variables"], 4)
        self.assertEqual(row["n_tests"], 16)
        self.assertEqual(row["n_failed_variables"], 2)
        self.assertEqual(row["n_failed_tests"], 3)
        self.assertAlmostEqual(row["F1"], 50.0)
        self.assertAlmostEqual(row["F2"], 18.75)
        self.assertAlmostEqual(row["nse"], 0.109375)
        self.assertAlmostEqual(row["F3"], 9.859155, places=6)
        expected = 100.0 - math.sqrt(50.0**2 + 18.75**2 + (0.109375 / 0.01109375) ** 2) / 1.732
        self.assertAlmostEqual(row["wqi"], expected, places=10)
        self.assertAlmostEqual(row["wqi"], 68.647, places=3)
        self.assertEqual(row["category"], "Fair")

    def test_range_objective_uses_violated_bound(self) -> None:
        # pH 6.0 below min 6.5: 6.5/6.0 - 1 = 0.083333; pH 9.35 above max 8.5: 9.35/8.5 - 1 = 0.1
        exc = wqi.excursions(np.array([6.0, 7.0, 9.35]), wqi.Objective(6.5, 8.5))
        np.testing.assert_allclose(exc, [6.5 / 6.0 - 1.0, 0.0, 0.1])
        data = wide([6, 6, 6, 6], [1, 1, 1, 1], [6.0, 7.0, 9.35, 8.5], [5, 5, 5, 5])
        row = wqi.wqi_table(data, OBJECTIVES).loc[0]
        self.assertEqual(row["n_failed_variables"], 1)
        self.assertEqual(row["n_failed_tests"], 2)
        self.assertAlmostEqual(row["nse"], (6.5 / 6.0 - 1.0 + 0.1) / 16)

    def test_value_equal_to_objective_passes(self) -> None:
        np.testing.assert_array_equal(wqi.excursions(np.array([5.0]), wqi.Objective(minimum=5.0)), 0)
        np.testing.assert_array_equal(wqi.excursions(np.array([2.0]), wqi.Objective(maximum=2.0)), 0)

    def test_zero_value_below_minimum_gives_f3_100(self) -> None:
        data = wide([0, 6, 6, 6], [1, 1, 1, 1], [7, 7, 7, 7], [5, 5, 5, 5])
        row = wqi.wqi_table(data, OBJECTIVES).loc[0]
        self.assertEqual(row["F3"], 100.0)
        self.assertTrue(0.0 <= row["wqi"] < 45.0)

    def test_everything_failing_is_floored_at_zero(self) -> None:
        data = pd.DataFrame({"variable": ["nitrate"] * 4, "value": [1e9] * 4})
        result = wqi.ccme_wqi(data, OBJECTIVES)
        self.assertEqual(result["wqi"], 0.0)
        self.assertEqual(result["category"], "Poor")

    def test_categories(self) -> None:
        cases = {100.0: "Excellent", 95.0: "Excellent", 94.9: "Good", 80.0: "Good",
                 79.9: "Fair", 65.0: "Fair", 64.9: "Marginal", 45.0: "Marginal",
                 44.9: "Poor", 0.0: "Poor"}
        for value, name in cases.items():
            with self.subTest(value=value):
                self.assertEqual(wqi.categorize(value), name)
        with self.assertRaises(ValueError):
            wqi.categorize(101.0)


class TestTables(unittest.TestCase):
    def test_long_and_wide_layouts_agree(self) -> None:
        long = MIXED.melt(id_vars=["station", "date"], var_name="variable", value_name="value")
        from_wide = wqi.wqi_table(MIXED, OBJECTIVES)
        from_long = wqi.wqi_table(long, OBJECTIVES, layout="long")
        pd.testing.assert_frame_equal(from_wide, from_long)

    def test_per_station(self) -> None:
        data = pd.concat([ALL_PASS, MIXED.assign(station="B")], ignore_index=True)
        table = wqi.wqi_table(data, OBJECTIVES)
        self.assertEqual(list(table["station"]), ["A", "B"])
        self.assertEqual(table.loc[0, "wqi"], 100.0)
        self.assertAlmostEqual(table.loc[1, "wqi"], 68.647, places=3)

    def test_per_period_labels(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wqi.MinimumDataWarning)
            yearly = wqi.wqi_table(MIXED, OBJECTIVES, period="year")
            quarterly = wqi.wqi_table(MIXED, OBJECTIVES, period="quarter")
            monthly = wqi.wqi_table(MIXED, OBJECTIVES, period="month")
        self.assertEqual(list(yearly["period"]), ["2025"])
        self.assertEqual(list(quarterly["period"]), ["2025Q1", "2025Q2", "2025Q3", "2025Q4"])
        self.assertEqual(list(monthly["period"]), ["2025-01", "2025-04", "2025-07", "2025-10"])
        # Q2 holds only the second sample: nitrate 3 fails, excursion 0.5 over 4 tests
        q2 = quarterly.loc[1]
        self.assertAlmostEqual(q2["F1"], 25.0)
        self.assertAlmostEqual(q2["F2"], 25.0)
        self.assertAlmostEqual(q2["nse"], 0.125)

    def test_missing_values_are_not_tests(self) -> None:
        data = MIXED.copy()
        data.loc[0, "turbidity"] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wqi.MinimumDataWarning)
            row = wqi.wqi_table(data, OBJECTIVES).loc[0]
        self.assertEqual(row["n_tests"], 15)

    def test_no_date_column_is_fine_without_period(self) -> None:
        table = wqi.wqi_table(MIXED.drop(columns="date"), OBJECTIVES)
        self.assertAlmostEqual(table.loc[0, "wqi"], 68.647, places=3)
        with self.assertRaisesRegex(ValueError, "needs the date column"):
            wqi.wqi_table(MIXED.drop(columns="date"), OBJECTIVES, period="year")


class TestWarnings(unittest.TestCase):
    def test_too_few_samples_warns(self) -> None:
        with self.assertWarns(wqi.MinimumDataWarning):
            table = wqi.wqi_table(MIXED.iloc[:3], OBJECTIVES)
        self.assertFalse(table.loc[0, "meets_minimum_data"])
        self.assertEqual(table.loc[0, "min_samples_per_variable"], 3)

    def test_too_few_variables_warns(self) -> None:
        with self.assertWarns(wqi.MinimumDataWarning):
            table = wqi.wqi_table(MIXED.drop(columns="turbidity"),
                                  {k: v for k, v in OBJECTIVES.items() if k != "turbidity"})
        self.assertEqual(table.loc[0, "n_variables"], 3)
        self.assertFalse(table.loc[0, "meets_minimum_data"])

    def test_enough_data_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            wqi.wqi_table(MIXED, OBJECTIVES)

    def test_variable_without_objective_is_ignored_with_warning(self) -> None:
        data = MIXED.assign(salinity=[30, 31, 32, 33])
        with self.assertWarnsRegex(wqi.ObjectiveCoverageWarning, "salinity"):
            table = wqi.wqi_table(data, OBJECTIVES)
        self.assertEqual(table.loc[0, "n_variables"], 4)

    def test_objective_without_data_warns(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wqi.wqi_table(MIXED.drop(columns="turbidity"), OBJECTIVES)
        messages = " ".join(str(w.message) for w in caught)
        self.assertIn("turbidity", messages)


class TestValidation(unittest.TestCase):
    def test_bad_objectives(self) -> None:
        bad = [
            {},
            {"x": {}},
            {"x": {"min": 5, "max": 2}},
            {"x": {"max": -1}},
            {"x": {"max": "10"}},
            {"x": {"limit": 3}},
            {"x": 3},
        ]
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                wqi.parse_objectives(spec)

    def test_negative_values_rejected(self) -> None:
        data = MIXED.copy()
        data.loc[0, "turbidity"] = -1.0
        with self.assertRaisesRegex(ValueError, "Negative"):
            wqi.wqi_table(data, OBJECTIVES)

    def test_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            wqi.wqi_table(MIXED, OBJECTIVES, period="week")
        with self.assertRaises(ValueError):
            wqi.wqi_table(MIXED.rename(columns={"station": "site"}), OBJECTIVES)
        with self.assertRaises(ValueError):
            wqi.wqi_table(MIXED, OBJECTIVES, layout="long")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wqi.ObjectiveCoverageWarning)
            with self.assertRaisesRegex(ValueError, "has an objective"):
                wqi.wqi_table(MIXED, wqi.parse_objectives({"chloride": {"max": 100}}))
        with self.assertRaisesRegex(ValueError, "numeric"):
            wqi.wqi_table(MIXED.assign(do=["a", "b", "c", "d"]), OBJECTIVES)


if __name__ == "__main__":
    unittest.main()
