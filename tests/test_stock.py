"""Tests for bluecarbon.stock, including hand-computed unit conversions."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy import stats

from bluecarbon import stock


def make_core(core_id: str, layers: list[tuple[float, float, float, float]],
              site: str | None = None) -> pd.DataFrame:
    """Build an interval table from (top, bottom, bulk density, OC %) tuples."""
    df = pd.DataFrame(layers, columns=["depth_top_cm", "depth_bottom_cm",
                                       "dry_bulk_density_g_cm3", "organic_carbon_pct"])
    df.insert(0, "core_id", core_id)
    if site is not None:
        df.insert(0, "site_id", site)
    return df


class TestUnitConversion(unittest.TestCase):
    def test_conversion_constant(self) -> None:
        # 1 ha = 100 m x 100 m = 10^4 cm x 10^4 cm = 10^8 cm2; 1 Mg = 10^6 g.
        cm2_per_ha = (100 * 100) ** 2
        self.assertEqual(cm2_per_ha, 10**8)
        self.assertEqual(stock.G_CM2_TO_MG_HA, cm2_per_ha / 10**6)
        self.assertEqual(stock.G_CM2_TO_MG_HA, 100.0)

    def test_one_gram_per_cm2_is_100_Mg_per_ha(self) -> None:
        # BD 1 g/cm3 at 100 % OC over 1 cm = 1 g C/cm2 = 100 Mg C/ha.
        cores = stock.core_stocks(make_core("c", [(0, 1, 1.0, 100.0)]), reference_depth_cm=1)
        self.assertAlmostEqual(cores.loc[0, "stock_Mg_ha"], 100.0)

    def test_carbon_density(self) -> None:
        # 0.5 g/cm3 x 10 % = 0.05 g C/cm3
        self.assertAlmostEqual(float(stock.carbon_density(0.5, 10.0)), 0.05)

    def test_hand_computed_metre_stock(self) -> None:
        # 0.05 g C/cm3 x 100 cm = 5 g C/cm2 = 500 Mg C/ha; x 44/12 = 1833.33 Mg CO2e/ha
        cores = stock.core_stocks(make_core("c", [(0, 50, 0.5, 10.0), (50, 100, 0.5, 10.0)]))
        self.assertAlmostEqual(cores.loc[0, "stock_Mg_ha"], 500.0)
        self.assertAlmostEqual(cores.loc[0, "stock_CO2e_Mg_ha"], 500.0 * 44.0 / 12.0)
        self.assertAlmostEqual(cores.loc[0, "stock_CO2e_Mg_ha"], 1833.3333333, places=6)
        self.assertTrue(cores.loc[0, "complete_to_reference"])

    def test_two_layer_hand_case(self) -> None:
        # layer 1: 0.4 x 8 % = 0.032 g/cm3 x 30 cm = 0.96 g/cm2 = 96 Mg/ha
        # layer 2: 0.8 x 3 % = 0.024 g/cm3 x 70 cm = 1.68 g/cm2 = 168 Mg/ha
        table = stock.interval_stocks(make_core("c", [(0, 30, 0.4, 8.0), (30, 100, 0.8, 3.0)]))
        np.testing.assert_allclose(table["stock_Mg_ha"], [96.0, 168.0])
        cores = stock.core_stocks(make_core("c", [(0, 30, 0.4, 8.0), (30, 100, 0.8, 3.0)]))
        self.assertAlmostEqual(cores.loc[0, "stock_Mg_ha"], 264.0)


class TestDepthHandling(unittest.TestCase):
    def test_interval_truncated_at_reference_depth(self) -> None:
        # 0-150 cm at 0.05 g/cm3: only the top 100 cm counts -> 500 Mg/ha
        cores = stock.core_stocks(make_core("c", [(0, 150, 0.5, 10.0)]))
        self.assertAlmostEqual(cores.loc[0, "stock_Mg_ha"], 500.0)
        self.assertAlmostEqual(cores.loc[0, "sampled_depth_cm"], 100.0)

    def test_other_reference_depth(self) -> None:
        cores = stock.core_stocks(make_core("c", [(0, 150, 0.5, 10.0)]), reference_depth_cm=30)
        self.assertAlmostEqual(cores.loc[0, "stock_Mg_ha"], 150.0)

    def test_short_core_reported_not_extrapolated(self) -> None:
        cores = stock.core_stocks(make_core("c", [(0, 60, 0.5, 10.0)]))
        row = cores.loc[0]
        self.assertAlmostEqual(row["stock_Mg_ha"], 300.0)
        self.assertAlmostEqual(row["sampled_depth_cm"], 60.0)
        self.assertAlmostEqual(row["shortfall_cm"], 40.0)
        self.assertFalse(row["reaches_reference_depth"])
        self.assertFalse(row["extrapolated"])
        self.assertFalse(row["complete_to_reference"])

    def test_short_core_extrapolated_with_deepest_interval(self) -> None:
        # measured: 0.05x30 + 0.02x30 = 2.1 g/cm2 = 210 Mg/ha
        # extrapolated: 0.02 g/cm3 x 40 cm = 0.8 g/cm2 = 80 Mg/ha
        layers = [(0, 30, 0.5, 10.0), (30, 60, 1.0, 2.0)]
        row = stock.core_stocks(make_core("c", layers), extrapolate=True).loc[0]
        self.assertAlmostEqual(row["measured_stock_Mg_ha"], 210.0)
        self.assertAlmostEqual(row["extrapolated_stock_Mg_ha"], 80.0)
        self.assertAlmostEqual(row["stock_Mg_ha"], 290.0)
        self.assertTrue(row["extrapolated"])
        self.assertTrue(row["complete_to_reference"])

    def test_gap_reported_and_not_filled_by_default(self) -> None:
        layers = [(0, 40, 0.5, 10.0), (60, 100, 1.0, 3.0)]
        row = stock.core_stocks(make_core("c", layers)).loc[0]
        # 0.05x40 + 0.03x40 = 3.2 g/cm2 = 320 Mg/ha
        self.assertAlmostEqual(row["stock_Mg_ha"], 320.0)
        self.assertAlmostEqual(row["gap_cm"], 20.0)
        self.assertAlmostEqual(row["measured_thickness_cm"], 80.0)
        self.assertFalse(row["gap_filled"])
        self.assertFalse(row["complete_to_reference"])
        self.assertTrue(row["reaches_reference_depth"])

    def test_gap_interpolated(self) -> None:
        layers = [(0, 40, 0.5, 10.0), (60, 100, 1.0, 3.0)]
        row = stock.core_stocks(make_core("c", layers), gap_fill="interpolate").loc[0]
        # gap: mean(0.05, 0.03) = 0.04 g/cm3 x 20 cm = 0.8 g/cm2 = 80 Mg/ha
        self.assertAlmostEqual(row["gap_filled_stock_Mg_ha"], 80.0)
        self.assertAlmostEqual(row["stock_Mg_ha"], 400.0)
        self.assertTrue(row["gap_filled"])
        self.assertTrue(row["complete_to_reference"])

    def test_surface_gap_uses_first_interval(self) -> None:
        layers = [(10, 100, 0.5, 10.0)]
        row = stock.core_stocks(make_core("c", layers), gap_fill="interpolate").loc[0]
        self.assertAlmostEqual(row["gap_cm"], 10.0)
        self.assertAlmostEqual(row["stock_Mg_ha"], 500.0)

    def test_unsorted_rows_are_sorted(self) -> None:
        layers = [(50, 100, 0.5, 10.0), (0, 50, 0.5, 10.0)]
        self.assertAlmostEqual(stock.core_stocks(make_core("c", layers)).loc[0, "stock_Mg_ha"], 500.0)


class TestSiteSummary(unittest.TestCase):
    def setUp(self) -> None:
        # Three cores with stocks 400, 500 and 600 Mg C/ha.
        frames = [make_core(f"c{i}", [(0, 100, 0.5, oc)], site="A")
                  for i, oc in enumerate([8.0, 10.0, 12.0])]
        self.cores = stock.core_stocks(pd.concat(frames, ignore_index=True))

    def test_mean_se_and_confidence_interval(self) -> None:
        row = stock.site_summary(self.cores).loc[0]
        # mean 500, sd 100, se 100/sqrt(3) = 57.735, t(0.975, 2) = 4.3027
        self.assertEqual(row["n_cores"], 3)
        self.assertAlmostEqual(row["mean_stock_Mg_ha"], 500.0)
        self.assertAlmostEqual(row["sd_Mg_ha"], 100.0)
        self.assertAlmostEqual(row["se_Mg_ha"], 57.7350269, places=6)
        half = 4.302652729911275 * 100.0 / np.sqrt(3.0)
        self.assertAlmostEqual(stats.t.ppf(0.975, 2), 4.302652729911275, places=9)
        self.assertAlmostEqual(row["ci_low_Mg_ha"], 500.0 - half, places=6)
        self.assertAlmostEqual(row["ci_high_Mg_ha"], 500.0 + half, places=6)

    def test_area_scaling_and_co2e(self) -> None:
        row = stock.site_summary(self.cores, area_ha=10.0).loc[0]
        self.assertAlmostEqual(row["total_stock_Mg"], 5000.0)
        self.assertAlmostEqual(row["total_CO2e_Mg"], 5000.0 * 44.0 / 12.0)
        self.assertAlmostEqual(row["total_ci_low_Mg"], row["ci_low_Mg_ha"] * 10.0)

    def test_area_mapping_and_missing_site(self) -> None:
        row = stock.site_summary(self.cores, area_ha={"A": 2.0}).loc[0]
        self.assertAlmostEqual(row["total_stock_Mg"], 1000.0)
        with self.assertRaises(ValueError):
            stock.site_summary(self.cores, area_ha={"B": 2.0})

    def test_single_core_has_no_interval(self) -> None:
        cores = stock.core_stocks(make_core("c", [(0, 100, 0.5, 10.0)]))
        row = stock.site_summary(cores).loc[0]
        self.assertEqual(row["site_id"], "all")
        self.assertAlmostEqual(row["mean_stock_Mg_ha"], 500.0)
        self.assertTrue(np.isnan(row["se_Mg_ha"]))
        self.assertTrue(np.isnan(row["ci_low_Mg_ha"]))

    def test_complete_only_excludes_short_cores(self) -> None:
        frames = [make_core("full1", [(0, 100, 0.5, 10.0)]),
                  make_core("full2", [(0, 100, 0.5, 12.0)]),
                  make_core("short", [(0, 50, 0.5, 10.0)])]
        cores = stock.core_stocks(pd.concat(frames, ignore_index=True))
        everything = stock.site_summary(cores).loc[0]
        complete = stock.site_summary(cores, complete_only=True).loc[0]
        self.assertEqual(everything["n_cores"], 3)
        self.assertEqual(everything["n_cores_incomplete"], 1)
        self.assertEqual(complete["n_cores"], 2)
        self.assertEqual(complete["n_cores_incomplete"], 1)
        self.assertAlmostEqual(complete["mean_stock_Mg_ha"], 550.0)


class TestValidation(unittest.TestCase):
    def test_missing_column(self) -> None:
        df = make_core("c", [(0, 10, 0.5, 10.0)]).drop(columns="organic_carbon_pct")
        with self.assertRaisesRegex(ValueError, "missing required"):
            stock.core_stocks(df)

    def test_overlapping_intervals(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlapping"):
            stock.core_stocks(make_core("c", [(0, 20, 0.5, 10.0), (10, 30, 0.5, 10.0)]))

    def test_bad_values(self) -> None:
        bad_layers = [
            [(0, 10, 0.0, 10.0)],     # zero bulk density
            [(0, 10, 0.5, 120.0)],    # OC above 100 %
            [(0, 10, 0.5, -1.0)],     # negative OC
            [(10, 10, 0.5, 10.0)],    # zero thickness
            [(-5, 10, 0.5, 10.0)],    # negative depth
            [(0, 10, np.nan, 10.0)],  # missing value
        ]
        for layers in bad_layers:
            with self.subTest(layers=layers), self.assertRaises(ValueError):
                stock.core_stocks(make_core("c", layers))

    def test_bad_options(self) -> None:
        df = make_core("c", [(0, 10, 0.5, 10.0)])
        with self.assertRaises(ValueError):
            stock.core_stocks(df, reference_depth_cm=0)
        with self.assertRaises(ValueError):
            stock.core_stocks(df, gap_fill="linear")
        with self.assertRaises(ValueError):
            stock.site_summary(stock.core_stocks(df), confidence=1.5)

    def test_core_entirely_below_reference_depth(self) -> None:
        with self.assertRaisesRegex(ValueError, "no interval above"):
            stock.core_stocks(make_core("c", [(120, 150, 0.5, 10.0)]))

    def test_core_in_two_sites(self) -> None:
        df = make_core("c", [(0, 10, 0.5, 10.0), (10, 20, 0.5, 10.0)])
        df["site_id"] = ["A", "B"]
        with self.assertRaisesRegex(ValueError, "more than one site"):
            stock.core_stocks(df)


if __name__ == "__main__":
    unittest.main()
