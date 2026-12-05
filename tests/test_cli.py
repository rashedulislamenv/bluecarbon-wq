"""Tests of every CLI subcommand, run in-process on small temporary files."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bluecarbon import cli


def run(*argv: str) -> tuple[int, str, str]:
    """Run the CLI and return (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CliTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def path(self, name: str) -> str:
        return str(self.tmp / name)


class TestStockCli(CliTestCase):
    def setUp(self) -> None:
        super().setUp()
        pd.DataFrame(
            {
                "site_id": ["A", "A", "A", "B"],
                "core_id": ["a1", "a1", "a2", "b1"],
                "depth_top_cm": [0, 50, 0, 0],
                "depth_bottom_cm": [50, 100, 100, 50],
                "dry_bulk_density_g_cm3": [0.5, 0.5, 0.5, 1.0],
                "organic_carbon_pct": [10.0, 10.0, 12.0, 2.0],
            }
        ).to_csv(self.path("cores.csv"), index=False)

    def test_summary_to_stdout(self) -> None:
        code, out, _ = run("stock", "--input", self.path("cores.csv"), "--area-ha", "10")
        self.assertEqual(code, 0)
        table = pd.read_csv(io.StringIO(out))
        a = table.set_index("site_id").loc["A"]
        self.assertAlmostEqual(a["mean_stock_Mg_ha"], 550.0)   # cores of 500 and 600
        self.assertAlmostEqual(a["total_stock_Mg"], 5500.0)
        b = table.set_index("site_id").loc["B"]
        self.assertAlmostEqual(b["mean_stock_Mg_ha"], 100.0)   # 0.02 g/cm3 x 50 cm, measured
        self.assertEqual(b["n_cores_incomplete"], 1)

    def test_files_extrapolation_and_area_json(self) -> None:
        Path(self.path("areas.json")).write_text(json.dumps({"A": 2, "B": 4}), encoding="utf-8")
        code, _, _ = run("stock", "--input", self.path("cores.csv"), "--extrapolate",
                         "--areas-json", self.path("areas.json"),
                         "--cores-out", self.path("cores_out.csv"),
                         "--intervals-out", self.path("intervals.csv"),
                         "--output", self.path("summary.json"))
        self.assertEqual(code, 0)
        summary = {r["site_id"]: r for r in json.loads(Path(self.path("summary.json")).read_text())}
        self.assertAlmostEqual(summary["B"]["mean_stock_Mg_ha"], 200.0)
        self.assertAlmostEqual(summary["B"]["total_stock_Mg"], 800.0)
        cores = pd.read_csv(self.path("cores_out.csv")).set_index("core_id")
        self.assertTrue(cores.loc["b1", "extrapolated"])
        self.assertEqual(len(pd.read_csv(self.path("intervals.csv"))), 4)

    def test_invalid_input_returns_error(self) -> None:
        code, _, err = run("stock", "--input", self.path("missing.csv"))
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestSequesterCli(CliTestCase):
    def setUp(self) -> None:
        super().setUp()
        scenario = {
            "years": 10,
            "parameters": {"accretion_cm_yr": 0.5, "carbon_density_g_cm3": 0.03,
                           "initial_area_ha": 100.0},
            "uncertainty": {"accretion_cm_yr": {"dist": "uniform", "min": 0.4, "max": 0.6}},
        }
        Path(self.path("scenario.json")).write_text(json.dumps(scenario), encoding="utf-8")

    def test_deterministic_to_stdout(self) -> None:
        code, out, _ = run("sequester", "--scenario", self.path("scenario.json"))
        self.assertEqual(code, 0)
        table = pd.read_csv(io.StringIO(out))
        self.assertAlmostEqual(table["cumulative_net_CO2e_Mg"].iloc[-1], 5500.0)

    def test_monte_carlo_outputs_and_seed(self) -> None:
        args = ["sequester", "--scenario", self.path("scenario.json"), "--draws", "400",
                "--seed", "3", "--output", self.path("projection.csv"),
                "--mc-output", self.path("mc.csv")]
        code, out_a, _ = run(*args)
        self.assertEqual(code, 0)
        _, out_b, _ = run(*args)
        self.assertEqual(out_a, out_b)
        summary = json.loads(out_a)
        self.assertEqual(summary["n_draws"], 400)
        # uniform accretion 0.4-0.6 cm/yr -> 4400 to 6600 Mg CO2e
        self.assertGreater(summary["cumulative_net_CO2e_Mg_p05"], 4400.0)
        self.assertLess(summary["cumulative_net_CO2e_Mg_p95"], 6600.0)
        self.assertEqual(len(pd.read_csv(self.path("mc.csv"))), 10)
        self.assertEqual(len(pd.read_csv(self.path("projection.csv"))), 10)

    def test_bad_scenario(self) -> None:
        Path(self.path("bad.json")).write_text(json.dumps({"years": 5}), encoding="utf-8")
        code, _, err = run("sequester", "--scenario", self.path("bad.json"))
        self.assertEqual(code, 2)
        self.assertIn("parameters", err)


class TestPredictCli(CliTestCase):
    def setUp(self) -> None:
        super().setUp()
        rng = np.random.default_rng(0)
        n = 60
        data = pd.DataFrame(
            {
                "point_id": [f"p{i}" for i in range(n)],
                "site_id": [f"S{i % 6}" for i in range(n)],
                "vegetation_type": [["mangrove", "marsh", "seagrass"][i % 3] for i in range(n)],
                "mud_fraction": rng.uniform(0, 1, n),
            }
        )
        data["carbon_density_g_cm3"] = 0.01 + 0.03 * data["mud_fraction"]
        data.to_csv(self.path("train.csv"), index=False)
        data.drop(columns="carbon_density_g_cm3").head(5).to_csv(self.path("new.csv"), index=False)

    def test_cv_train_apply(self) -> None:
        common = ["--data", self.path("train.csv"), "--target", "carbon_density_g_cm3",
                  "--exclude", "point_id", "--n-estimators", "20"]
        code, out, _ = run("predict", "cv", *common, "--group", "site_id", "--splits", "3",
                           "--model", "gb", "--repeats", "2",
                           "--importance-out", self.path("importance.csv"),
                           "--folds-out", self.path("folds.csv"))
        self.assertEqual(code, 0)
        summary = json.loads(out)
        self.assertEqual(summary["features"], ["mud_fraction", "vegetation_type"])
        self.assertGreater(summary["r2_pooled"], 0.8)
        self.assertEqual(len(pd.read_csv(self.path("folds.csv"))), 3)
        self.assertEqual(pd.read_csv(self.path("importance.csv"))["feature"].iloc[0],
                         "mud_fraction")

        code, out, _ = run("predict", "train", *common, "--exclude", "point_id", "site_id",
                           "--model-out", self.path("model.joblib"))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["n_training_rows"], 60)
        self.assertTrue(Path(self.path("model.joblib")).is_file())

        code, _, _ = run("predict", "apply", "--model-file", self.path("model.joblib"),
                         "--data", self.path("new.csv"), "--output", self.path("predicted.csv"))
        self.assertEqual(code, 0)
        predicted = pd.read_csv(self.path("predicted.csv"))
        self.assertEqual(len(predicted), 5)
        expected = 0.01 + 0.03 * predicted["mud_fraction"]
        np.testing.assert_allclose(predicted["predicted_carbon_density_g_cm3"], expected,
                                   atol=0.005)

    def test_missing_model_file(self) -> None:
        code, _, err = run("predict", "apply", "--model-file", self.path("none.joblib"),
                           "--data", self.path("new.csv"))
        self.assertEqual(code, 2)
        self.assertIn("Model file not found", err)


class TestWqiCli(CliTestCase):
    def setUp(self) -> None:
        super().setUp()
        pd.DataFrame(
            {
                "station": ["A"] * 4,
                "date": ["2025-01-10", "2025-04-10", "2025-07-10", "2025-10-10"],
                "do": [6, 6, 4, 6],
                "nitrate": [1, 3, 1, 4],
                "ph": [7, 7, 7, 7],
                "turbidity": [5, 5, 5, 5],
            }
        ).to_csv(self.path("wq.csv"), index=False)
        objectives = {"description": "test objectives",
                      "objectives": {"do": {"min": 5}, "nitrate": {"max": 2},
                                     "ph": {"min": 6.5, "max": 8.5}, "turbidity": {"max": 10}}}
        Path(self.path("objectives.json")).write_text(json.dumps(objectives), encoding="utf-8")

    def test_station_index(self) -> None:
        code, out, err = run("wqi", "--input", self.path("wq.csv"),
                             "--objectives", self.path("objectives.json"))
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        table = pd.read_csv(io.StringIO(out))
        self.assertAlmostEqual(table.loc[0, "wqi"], 68.647, places=3)
        self.assertEqual(table.loc[0, "category"], "Fair")

    def test_period_output_warns_about_minimum_data(self) -> None:
        code, _, err = run("wqi", "--input", self.path("wq.csv"),
                           "--objectives", self.path("objectives.json"),
                           "--period", "quarter", "--output", self.path("wqi.json"))
        self.assertEqual(code, 0)
        self.assertIn("minimum data recommendation", err)
        rows = json.loads(Path(self.path("wqi.json")).read_text())
        self.assertEqual([r["period"] for r in rows], ["2025Q1", "2025Q2", "2025Q3", "2025Q4"])
        self.assertFalse(rows[0]["meets_minimum_data"])

    def test_bad_objectives_file(self) -> None:
        Path(self.path("bad.json")).write_text("{not json", encoding="utf-8")
        code, _, err = run("wqi", "--input", self.path("wq.csv"),
                           "--objectives", self.path("bad.json"))
        self.assertEqual(code, 2)
        self.assertIn("not valid JSON", err)


if __name__ == "__main__":
    unittest.main()
