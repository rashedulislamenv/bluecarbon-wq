"""Generate the SYNTHETIC sample data shipped in this directory.

Every file written by this script is artificial.  The numbers are drawn
from simple random models with a fixed seed so that the examples are
reproducible; they are not field measurements and do not describe any real
site, and the objectives and scenario values are illustrative only.

Run from anywhere::

    python examples/generate_sample_data.py

Files written next to this script:

``cores.csv``              sediment core intervals for 3 sites (14 cores)
``site_areas.json``        habitat area (ha) per site
``covariates.csv``         150 sampling points at 12 sites with covariates
                           and soil carbon density
``new_sites.csv``          8 points without carbon density, for prediction
``water_quality.csv``      12 monthly samples at 4 stations (wide layout)
``wq_objectives.json``     illustrative water-quality objectives
``sequester_scenario.json`` illustrative projection scenario
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260101
HERE = Path(__file__).resolve().parent

LAYERS_CM = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 75), (75, 100)]

# site_id: (cores, surface bulk density g/cm3, bulk density gain per cm,
#           surface organic carbon %, e-folding depth of organic carbon cm)
CORE_SITES = {
    "mangrove_A": (5, 0.45, 0.0025, 11.0, 160.0),
    "saltmarsh_B": (5, 0.55, 0.0035, 7.5, 120.0),
    "seagrass_C": (4, 0.95, 0.0030, 2.2, 90.0),
}
# Cores that deliberately stop above 100 cm: core_id -> last sampled depth (cm).
SHORT_CORES = {"mangrove_A-3": 75, "seagrass_C-2": 50}
# Cores with a deliberately missing interval: core_id -> (top, bottom) in cm.
GAP_CORES = {"saltmarsh_B-4": (30, 50)}

VEGETATION_BASE_DENSITY = {"mangrove": 0.030, "salt_marsh": 0.025, "seagrass": 0.008}
POINTS_PER_SITE = [14, 12, 13, 11, 12, 13, 12, 14, 12, 13, 12, 12]

# station: mean dissolved oxygen (mg/L), pH, turbidity (NTU), nitrate-N (mg/L),
#          total phosphorus (mg/L), chlorophyll-a (ug/L)
STATIONS = {
    "ST1": (7.6, 8.0, 3.0, 0.25, 0.030, 2.5),
    "ST2": (6.6, 7.9, 6.5, 0.55, 0.060, 5.5),
    "ST3": (5.6, 7.6, 9.5, 0.95, 0.095, 9.0),
    "ST4": (4.6, 7.2, 16.0, 1.60, 0.160, 15.0),
}
WQ_VARIABLES = [
    "dissolved_oxygen_mg_L",
    "pH",
    "turbidity_NTU",
    "nitrate_n_mg_L",
    "total_phosphorus_mg_L",
    "chlorophyll_a_ug_L",
]


def make_cores(rng: np.random.Generator) -> pd.DataFrame:
    """Synthetic core intervals: bulk density rises and organic carbon falls with depth."""
    rows = []
    for site, (n_cores, bd0, bd_slope, oc0, oc_scale) in CORE_SITES.items():
        for k in range(1, n_cores + 1):
            core_id = f"{site}-{k}"
            core_factor = rng.normal(1.0, 0.10)
            for top, bottom in LAYERS_CM:
                if bottom > SHORT_CORES.get(core_id, 100):
                    continue
                if GAP_CORES.get(core_id) == (top, bottom):
                    continue
                mid = 0.5 * (top + bottom)
                bd = (bd0 + bd_slope * mid) * rng.normal(1.0, 0.05)
                oc = oc0 * np.exp(-mid / oc_scale) * core_factor * rng.normal(1.0, 0.08)
                rows.append(
                    {
                        "site_id": site,
                        "core_id": core_id,
                        "depth_top_cm": top,
                        "depth_bottom_cm": bottom,
                        "dry_bulk_density_g_cm3": round(float(bd), 3),
                        "organic_carbon_pct": round(float(oc), 2),
                    }
                )
    return pd.DataFrame(rows)


def _covariate_rows(
    rng: np.random.Generator, site: str, vegetation: str, n: int, site_effect: float
) -> list[dict[str, object]]:
    rows = []
    for j in range(1, n + 1):
        if vegetation == "seagrass":
            elevation = rng.uniform(-2.0, -0.3)
            salinity = rng.normal(32.0, 2.0)
        elif vegetation == "salt_marsh":
            elevation = rng.uniform(0.3, 1.2)
            salinity = rng.normal(22.0, 5.0)
        else:
            elevation = rng.uniform(0.0, 0.8)
            salinity = rng.normal(26.0, 5.0)
        distance = rng.uniform(1.0, 200.0)
        mud = rng.beta(4.0, 2.5)
        density = (
            VEGETATION_BASE_DENSITY[vegetation]
            + 0.015 * mud
            - 0.00002 * distance
            - 0.0002 * (salinity - 25.0)
            + site_effect
            + rng.normal(0.0, 0.003)
        )
        rows.append(
            {
                "point_id": f"{site}-P{j:02d}",
                "site_id": site,
                "vegetation_type": vegetation,
                "salinity_psu": round(float(salinity), 1),
                "elevation_msl_m": round(float(elevation), 2),
                "distance_to_channel_m": round(float(distance), 1),
                "mud_fraction": round(float(mud), 3),
                "carbon_density_g_cm3": round(max(float(density), 0.002), 4),
            }
        )
    return rows


def make_covariates(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic covariate table (with target) and a small table of new points (without)."""
    vegetation_cycle = ["mangrove", "salt_marsh", "seagrass"]
    rows: list[dict[str, object]] = []
    for i, n in enumerate(POINTS_PER_SITE):
        vegetation = vegetation_cycle[i % 3]
        rows += _covariate_rows(rng, f"S{i + 1:02d}", vegetation, n, rng.normal(0.0, 0.003))
    new_rows: list[dict[str, object]] = []
    for i, vegetation in enumerate(["mangrove", "salt_marsh", "seagrass", "mangrove"]):
        new_rows += _covariate_rows(rng, f"N{i + 1:02d}", vegetation, 2, 0.0)
    new_points = pd.DataFrame(new_rows).drop(columns="carbon_density_g_cm3")
    return pd.DataFrame(rows), new_points


def make_water_quality(rng: np.random.Generator) -> pd.DataFrame:
    """Synthetic monthly water-quality samples at four stations (wide layout)."""
    dates = pd.date_range("2025-01-01", periods=12, freq="MS") + pd.Timedelta(days=14)
    rows = []
    for station, (do, ph, turbidity, nitrate, phosphorus, chlorophyll) in STATIONS.items():
        for month, date in enumerate(dates):
            season = np.sin(2.0 * np.pi * (month - 3) / 12.0)
            rows.append(
                {
                    "station": station,
                    "date": date.strftime("%Y-%m-%d"),
                    "dissolved_oxygen_mg_L": round(float(do - 0.8 * season + rng.normal(0, 0.4)), 2),
                    "pH": round(float(ph + rng.normal(0, 0.15)), 2),
                    "turbidity_NTU": round(float(turbidity * rng.lognormal(0, 0.35)), 1),
                    "nitrate_n_mg_L": round(float(nitrate * rng.lognormal(0, 0.30)), 3),
                    "total_phosphorus_mg_L": round(float(phosphorus * rng.lognormal(0, 0.30)), 3),
                    "chlorophyll_a_ug_L": round(
                        float(chlorophyll * (1 + 0.3 * season) * rng.lognormal(0, 0.30)), 2
                    ),
                }
            )
    return pd.DataFrame(rows, columns=["station", "date", *WQ_VARIABLES])


def write_json(name: str, data: dict[str, object]) -> None:
    (HERE / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    rng = np.random.default_rng(SEED)
    make_cores(rng).to_csv(HERE / "cores.csv", index=False)
    covariates, new_points = make_covariates(rng)
    covariates.to_csv(HERE / "covariates.csv", index=False)
    new_points.to_csv(HERE / "new_sites.csv", index=False)
    make_water_quality(rng).to_csv(HERE / "water_quality.csv", index=False)

    write_json(
        "site_areas.json",
        {"mangrove_A": 120.0, "saltmarsh_B": 85.0, "seagrass_C": 240.0},
    )
    write_json(
        "wq_objectives.json",
        {
            "description": "ILLUSTRATIVE objectives for the synthetic example only. These are "
            "not the official guidelines of any jurisdiction. Replace them with the "
            "objectives that apply to your water body and designated use.",
            "objectives": {
                "dissolved_oxygen_mg_L": {"min": 5.0},
                "pH": {"min": 7.0, "max": 8.7},
                "turbidity_NTU": {"max": 10.0},
                "nitrate_n_mg_L": {"max": 1.0},
                "total_phosphorus_mg_L": {"max": 0.1},
                "chlorophyll_a_ug_L": {"max": 10.0},
            },
        },
    )
    write_json(
        "sequester_scenario.json",
        {
            "description": "ILLUSTRATIVE synthetic scenario. All values, including the emission "
            "fraction and release rate, are assumptions chosen for demonstration.",
            "years": 30,
            "parameters": {
                "accretion_cm_yr": 0.4,
                "carbon_density_g_cm3": 0.03,
                "initial_area_ha": 500.0,
                "area_change_rate_per_yr": -0.01,
                "stock_Mg_ha": 300.0,
                "emission_fraction": 0.5,
                "emission_rate_per_yr": 0.1,
            },
            "uncertainty": {
                "accretion_cm_yr": {"dist": "normal", "mean": 0.4, "sd": 0.1, "min": 0.0},
                "carbon_density_g_cm3": {"dist": "lognormal", "mean": 0.03, "sd": 0.006},
                "area_change_rate_per_yr": {"dist": "uniform", "min": -0.02, "max": 0.0},
                "emission_fraction": {"dist": "triangular", "min": 0.25, "mode": 0.5, "max": 0.75},
            },
        },
    )
    print(f"Synthetic sample data written to {HERE}")


if __name__ == "__main__":
    main()
