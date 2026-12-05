"""Tests for bluecarbon.sequester against hand calculations."""

from __future__ import annotations

import math
import unittest

import numpy as np

from bluecarbon import sequester

BASE = {"accretion_cm_yr": 0.5, "carbon_density_g_cm3": 0.03, "initial_area_ha": 100.0}


class TestBurialRate(unittest.TestCase):
    def test_hand_computed(self) -> None:
        # 0.5 cm/yr x 0.03 g C/cm3 = 0.015 g C/cm2/yr = 150 g C/m2/yr = 1.5 Mg C/ha/yr
        rate = float(sequester.burial_rate(0.5, 0.03))
        self.assertAlmostEqual(rate, 150.0)
        self.assertAlmostEqual(rate * sequester.G_M2_TO_MG_HA, 1.5)

    def test_unit_constant(self) -> None:
        # 1 g/m2 = 10^4 g/ha = 0.01 Mg/ha
        self.assertEqual(sequester.G_M2_TO_MG_HA, 1.0e4 / 1.0e6)

    def test_negative_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sequester.burial_rate(-0.1, 0.03)
        with self.assertRaises(ValueError):
            sequester.burial_rate(0.1, -0.03)


class TestProjection(unittest.TestCase):
    def test_constant_area(self) -> None:
        # 1.5 Mg C/ha/yr x 100 ha = 150 Mg C/yr; 10 yr = 1500 Mg C = 5500 Mg CO2e
        out = sequester.project(10, BASE)
        self.assertEqual(len(out), 10)
        np.testing.assert_allclose(out["burial_Mg_C"], 150.0)
        np.testing.assert_allclose(out["emission_Mg_C"], 0.0)
        self.assertAlmostEqual(out["cumulative_net_Mg_C"].iloc[-1], 1500.0)
        self.assertAlmostEqual(out["cumulative_net_CO2e_Mg"].iloc[-1], 5500.0)

    def test_area_loss_with_emission_hand_case(self) -> None:
        params = {**BASE, "area_change_rate_per_yr": -0.1, "stock_Mg_ha": 200.0,
                  "emission_fraction": 0.5, "emission_rate_per_yr": math.log(2.0)}
        out = sequester.project(2, params)
        # Year 1: area 100 -> 90, mean 95 ha; burial 1.5 x 95 = 142.5 Mg C
        #         lost 10 ha x 200 x 0.5 = 1000 Mg C enters the pool;
        #         k = ln 2 releases half each year: emission 500, pool left 500
        # Year 2: area 90 -> 81, mean 85.5 ha; burial 128.25 Mg C
        #         lost 9 ha -> +900 Mg C, pool 1400; emission 700
        np.testing.assert_allclose(out["area_ha"], [90.0, 81.0])
        np.testing.assert_allclose(out["burial_Mg_C"], [142.5, 128.25])
        np.testing.assert_allclose(out["emission_Mg_C"], [500.0, 700.0])
        np.testing.assert_allclose(out["net_Mg_C"], [-357.5, -571.75])
        self.assertAlmostEqual(out["cumulative_net_Mg_C"].iloc[-1], -929.25)
        self.assertAlmostEqual(out["cumulative_net_CO2e_Mg"].iloc[-1], -929.25 * 44.0 / 12.0)

    def test_restoration_adds_area_without_emission(self) -> None:
        params = {**BASE, "area_change_rate_per_yr": 0.1, "stock_Mg_ha": 200.0,
                  "emission_fraction": 0.5, "emission_rate_per_yr": 1.0}
        out = sequester.project(2, params)
        # mean areas 105 and 115.5 ha
        np.testing.assert_allclose(out["area_ha"], [110.0, 121.0])
        np.testing.assert_allclose(out["burial_Mg_C"], [157.5, 173.25])
        np.testing.assert_allclose(out["emission_Mg_C"], 0.0)

    def test_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required"):
            sequester.project(5, {"accretion_cm_yr": 0.5})
        with self.assertRaisesRegex(ValueError, "Unknown parameter"):
            sequester.project(5, {**BASE, "discount_rate": 0.03})
        with self.assertRaises(ValueError):
            sequester.project(0, BASE)
        with self.assertRaises(ValueError):
            sequester.project(2.5, BASE)
        with self.assertRaises(ValueError):
            sequester.project(5, {**BASE, "emission_fraction": 1.2})
        with self.assertRaises(ValueError):
            sequester.project(5, {**BASE, "area_change_rate_per_yr": -1.5})
        with self.assertRaisesRegex(ValueError, "single number"):
            sequester.project(5, {**BASE, "accretion_cm_yr": {"dist": "uniform"}})


class TestMonteCarlo(unittest.TestCase):
    UNCERTAIN = {
        **BASE,
        "accretion_cm_yr": {"dist": "normal", "mean": 0.5, "sd": 0.1, "min": 0.0},
        "carbon_density_g_cm3": {"dist": "lognormal", "mean": 0.03, "sd": 0.005},
        "area_change_rate_per_yr": {"dist": "uniform", "min": -0.02, "max": 0.0},
        "stock_Mg_ha": 200.0,
        "emission_fraction": {"dist": "triangular", "min": 0.2, "mode": 0.5, "max": 0.8},
        "emission_rate_per_yr": 0.1,
    }

    def test_constants_reproduce_deterministic_projection(self) -> None:
        result = sequester.monte_carlo(10, BASE, n_draws=50, seed=1)
        self.assertAlmostEqual(result.summary["cumulative_net_CO2e_Mg_median"], 5500.0)
        self.assertAlmostEqual(result.summary["cumulative_net_CO2e_Mg_p05"], 5500.0)
        self.assertAlmostEqual(result.summary["cumulative_net_CO2e_Mg_p95"], 5500.0)

    def test_same_seed_same_result(self) -> None:
        a = sequester.monte_carlo(20, self.UNCERTAIN, n_draws=500, seed=123)
        b = sequester.monte_carlo(20, self.UNCERTAIN, n_draws=500, seed=123)
        np.testing.assert_array_equal(a.final_draws, b.final_draws)
        self.assertEqual(a.summary, b.summary)

    def test_different_seed_different_draws(self) -> None:
        a = sequester.monte_carlo(20, self.UNCERTAIN, n_draws=500, seed=1)
        b = sequester.monte_carlo(20, self.UNCERTAIN, n_draws=500, seed=2)
        self.assertFalse(np.array_equal(a.final_draws, b.final_draws))

    def test_quantiles_are_ordered(self) -> None:
        result = sequester.monte_carlo(20, self.UNCERTAIN, n_draws=500, seed=5)
        self.assertEqual(len(result.yearly), 20)
        self.assertEqual(result.final_draws.shape, (500,))
        self.assertTrue((result.yearly["p05"] <= result.yearly["median"]).all())
        self.assertTrue((result.yearly["median"] <= result.yearly["p95"]).all())

    def test_sampled_distributions(self) -> None:
        rng = np.random.default_rng(0)
        n = 20000
        draws = sequester.sample_parameter(
            "carbon_density_g_cm3", {"dist": "lognormal", "mean": 0.03, "sd": 0.006}, n, rng)
        self.assertAlmostEqual(draws.mean(), 0.03, delta=0.0003)
        self.assertAlmostEqual(draws.std(), 0.006, delta=0.0003)
        draws = sequester.sample_parameter(
            "accretion_cm_yr", {"dist": "normal", "mean": 0.1, "sd": 0.2, "min": 0.0}, n, rng)
        self.assertGreaterEqual(draws.min(), 0.0)
        draws = sequester.sample_parameter(
            "emission_fraction", {"dist": "uniform", "min": 0.2, "max": 0.4}, n, rng)
        self.assertTrue(((draws >= 0.2) & (draws <= 0.4)).all())

    def test_out_of_range_draws_rejected(self) -> None:
        params = {**BASE, "accretion_cm_yr": {"dist": "normal", "mean": 0.1, "sd": 0.5}}
        with self.assertRaisesRegex(ValueError, "bound the distribution"):
            sequester.monte_carlo(5, params, n_draws=1000, seed=0)

    def test_bad_distribution_specs(self) -> None:
        bad_specs = [
            {"dist": "gamma", "mean": 1.0},
            {"dist": "normal", "mean": 0.5},
            {"dist": "normal", "mean": 0.5, "sd": -1.0},
            {"dist": "uniform", "min": 1.0, "max": 0.5},
            {"dist": "triangular", "min": 0.0, "mode": 2.0, "max": 1.0},
            {"dist": "lognormal", "mean": -1.0, "sd": 0.1},
            "0.5",
        ]
        for spec in bad_specs:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                sequester.monte_carlo(5, {**BASE, "accretion_cm_yr": spec}, n_draws=10, seed=0)

    def test_bad_draw_count(self) -> None:
        with self.assertRaises(ValueError):
            sequester.monte_carlo(5, BASE, n_draws=1)


if __name__ == "__main__":
    unittest.main()
