"""Run every bluecarbon tool on the SYNTHETIC sample data in this directory.

The sample data are artificial (see ``generate_sample_data.py``); the
numbers printed here illustrate the tools and say nothing about real sites.

Run from the repository root::

    python examples/run_demo.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(HERE.parent))

from bluecarbon import predict, sequester, stock, wqi  # noqa: E402

FEATURES = [
    "salinity_psu",
    "elevation_msl_m",
    "distance_to_channel_m",
    "mud_fraction",
    "vegetation_type",
]
TARGET = "carbon_density_g_cm3"


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def demo_stock() -> None:
    heading("1. stock: soil carbon stock to 100 cm (synthetic cores)")
    cores_csv = pd.read_csv(HERE / "cores.csv")
    areas = json.loads((HERE / "site_areas.json").read_text(encoding="utf-8"))

    cores = stock.core_stocks(cores_csv, reference_depth_cm=100.0)
    incomplete = cores.loc[~cores["complete_to_reference"],
                           ["core_id", "sampled_depth_cm", "gap_cm", "shortfall_cm", "stock_Mg_ha"]]
    print("Cores not covering the full 100 cm (measured part only):")
    print(incomplete.round(1).to_string(index=False))

    print("\nSite summary, complete cores only:")
    summary = stock.site_summary(cores, area_ha=areas, complete_only=True)
    print(summary[["site_id", "n_cores", "n_cores_incomplete", "mean_stock_Mg_ha", "se_Mg_ha",
                   "ci_low_Mg_ha", "ci_high_Mg_ha", "total_CO2e_Mg"]].round(1).to_string(index=False))

    print("\nSite summary with gap interpolation and flagged extrapolation of short cores:")
    filled = stock.core_stocks(cores_csv, gap_fill="interpolate", extrapolate=True)
    summary = stock.site_summary(filled, area_ha=areas)
    print(summary[["site_id", "n_cores", "mean_stock_Mg_ha", "se_Mg_ha", "ci_low_Mg_ha",
                   "ci_high_Mg_ha", "total_CO2e_Mg"]].round(1).to_string(index=False))


def demo_sequester() -> None:
    heading("2. sequester: 30-year projection (illustrative scenario)")
    scenario = json.loads((HERE / "sequester_scenario.json").read_text(encoding="utf-8"))
    parameters = scenario["parameters"]
    rate = float(sequester.burial_rate(parameters["accretion_cm_yr"],
                                       parameters["carbon_density_g_cm3"]))
    print(f"Burial rate: {rate:.1f} g C/m2/yr")
    projection = sequester.project(scenario["years"], parameters)
    print(projection.iloc[[0, 9, 19, 29]][["year", "area_ha", "cumulative_burial_Mg_C",
                                            "cumulative_emission_Mg_C",
                                            "cumulative_net_CO2e_Mg"]].round(1).to_string(index=False))
    result = sequester.monte_carlo(scenario["years"],
                                   {**parameters, **scenario["uncertainty"]},
                                   n_draws=5000, seed=42)
    s = result.summary
    print(f"Monte Carlo ({s['n_draws']} draws, seed {s['seed']}): cumulative net CO2e after "
          f"{s['years']} years: median {s['cumulative_net_CO2e_Mg_median']:.0f} Mg, "
          f"5-95% interval {s['cumulative_net_CO2e_Mg_p05']:.0f} to "
          f"{s['cumulative_net_CO2e_Mg_p95']:.0f} Mg")


def demo_predict(workdir: Path) -> None:
    heading("3. predict: soil carbon density from covariates (synthetic points)")
    data = pd.read_csv(HERE / "covariates.csv")
    for model in predict.MODELS:
        cv = predict.cross_validate_grouped(data, target=TARGET, group="site_id",
                                            features=FEATURES, model=model, n_splits=4,
                                            n_estimators=200, random_state=0)
        s = cv.summary
        print(f"{model}: grouped 4-fold CV by site, pooled R2 = {s['r2_pooled']:.3f}, "
              f"RMSE = {s['rmse_pooled']:.4f} g C/cm3, MAE = {s['mae_pooled']:.4f} g C/cm3")
        if model == "rf":
            print("Permutation importance (decrease in held-out R2), rf:")
            print(cv.importance.round(3).to_string(index=False))

    bundle = predict.train(data, target=TARGET, features=FEATURES, model="rf",
                           n_estimators=200, random_state=0)
    model_file = workdir / "carbon_density_rf.joblib"
    predict.save_model(bundle, model_file)
    reloaded = predict.load_model(model_file)
    new_sites = pd.read_csv(HERE / "new_sites.csv")
    new_sites[f"predicted_{TARGET}"] = predict.predict(reloaded, new_sites)
    print("Predictions for new points with the saved and reloaded rf model:")
    print(new_sites[["point_id", "vegetation_type", f"predicted_{TARGET}"]]
          .round(4).to_string(index=False))


def demo_wqi() -> None:
    heading("4. wqi: CCME Water Quality Index (synthetic samples, illustrative objectives)")
    samples = pd.read_csv(HERE / "water_quality.csv")
    objectives = wqi.load_objectives(HERE / "wq_objectives.json")
    columns = ["station", "period", "n_tests", "n_failed_tests", "F1", "F2", "F3", "wqi",
               "category", "meets_minimum_data"]
    print(wqi.wqi_table(samples, objectives)[columns].round(2).to_string(index=False))

    print("\nPer quarter (3 samples per variable, below the CCME minimum of 4):")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quarterly = wqi.wqi_table(samples, objectives, period="quarter")
    print(quarterly[quarterly["station"] == "ST3"][columns].round(2).to_string(index=False))
    for item in caught:
        print(f"warning: {item.message}")


def main() -> None:
    print("bluecarbon demo on SYNTHETIC data; results are illustrative only.")
    demo_stock()
    demo_sequester()
    with tempfile.TemporaryDirectory() as tmp:
        demo_predict(Path(tmp))
    demo_wqi()


if __name__ == "__main__":
    main()
