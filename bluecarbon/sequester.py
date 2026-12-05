"""Projection of soil carbon accumulation with scenario and Monte Carlo analysis.

Equations and units
-------------------
Burial rate from a vertical accretion rate ``a`` (cm yr-1, e.g. from 210Pb
dating supplied by the user) and soil carbon density ``rho_C`` (g C cm-3)::

    burial [g C m-2 yr-1]  = a * rho_C * 1e4       (1 m2 = 1e4 cm2)
    burial [Mg C ha-1 yr-1] = a * rho_C * 100      (1 g m-2 = 0.01 Mg ha-1)

Yearly projection for years t = 1..T with habitat area ``A`` (ha) and a
constant fractional area change rate ``r`` (yr-1; negative = loss,
positive = restoration)::

    A_t        = A_{t-1} * (1 + r)
    burial_t   = b * (A_{t-1} + A_t) / 2                      [Mg C yr-1]
    lost_t     = max(A_{t-1} - A_t, 0)                        [ha]
    pool_t     = pool_{t-1,after} + lost_t * S * f            [Mg C]
    emission_t = pool_t * (1 - exp(-k))                       [Mg C yr-1]
    pool_{t,after} = pool_t - emission_t
    net_t      = burial_t - emission_t

where ``b`` is the burial rate in Mg C ha-1 yr-1, ``S`` the soil carbon
stock of the converted area (Mg C ha-1, typically the top-metre stock from
:mod:`bluecarbon.stock`), ``f`` the fraction of that stock assumed to be
emitted eventually and ``k`` a first-order release constant (yr-1).  ``f``
and ``k`` are user assumptions, not measured quantities.  Cumulative net
carbon is converted to CO2-equivalent with 44/12; positive values are net
removals, negative values net emissions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .stock import C_TO_CO2

#: cm2 per m2.
CM2_PER_M2 = 1.0e4
#: 1 g C m-2 expressed in Mg C ha-1.
G_M2_TO_MG_HA = 0.01

#: Scenario parameters in the fixed order used for random sampling.
PARAMETER_NAMES: tuple[str, ...] = (
    "accretion_cm_yr",
    "carbon_density_g_cm3",
    "initial_area_ha",
    "area_change_rate_per_yr",
    "stock_Mg_ha",
    "emission_fraction",
    "emission_rate_per_yr",
)
REQUIRED_PARAMETERS: tuple[str, ...] = PARAMETER_NAMES[:3]
DISTRIBUTIONS: tuple[str, ...] = ("normal", "lognormal", "uniform", "triangular")

# Allowed (lower, upper) bounds of each parameter; None means unbounded.
_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "accretion_cm_yr": (0.0, None),
    "carbon_density_g_cm3": (0.0, None),
    "initial_area_ha": (0.0, None),
    "area_change_rate_per_yr": (-1.0, None),
    "stock_Mg_ha": (0.0, None),
    "emission_fraction": (0.0, 1.0),
    "emission_rate_per_yr": (0.0, None),
}


def burial_rate(
    accretion_cm_yr: float | np.ndarray, carbon_density_g_cm3: float | np.ndarray
) -> np.ndarray:
    """Return the carbon burial rate in g C m-2 yr-1.

    ``burial = accretion [cm yr-1] * carbon density [g C cm-3] * 1e4 [cm2 m-2]``.
    Multiply by 0.01 to obtain Mg C ha-1 yr-1.
    """
    accretion = np.asarray(accretion_cm_yr, dtype=float)
    density = np.asarray(carbon_density_g_cm3, dtype=float)
    if np.any(~np.isfinite(accretion)) or np.any(accretion < 0):
        raise ValueError("accretion_cm_yr must be a finite number >= 0.")
    if np.any(~np.isfinite(density)) or np.any(density < 0):
        raise ValueError("carbon_density_g_cm3 must be a finite number >= 0.")
    return accretion * density * CM2_PER_M2


def _check_years(years: int) -> int:
    if isinstance(years, bool) or int(years) != years or int(years) < 1:
        raise ValueError("years must be an integer >= 1.")
    return int(years)


def _check_parameters(parameters: Mapping[str, Any]) -> None:
    unknown = sorted(set(parameters) - set(PARAMETER_NAMES))
    if unknown:
        raise ValueError(f"Unknown parameter(s) {unknown}; allowed: {list(PARAMETER_NAMES)}")
    missing = [p for p in REQUIRED_PARAMETERS if p not in parameters]
    if missing:
        raise ValueError(f"Missing required parameter(s): {missing}")


def _check_bounds(name: str, values: np.ndarray) -> None:
    low, high = _BOUNDS[name]
    if np.any(~np.isfinite(values)):
        raise ValueError(f"Parameter '{name}' must be finite.")
    if (low is not None and np.any(values < low)) or (high is not None and np.any(values > high)):
        low_txt = "-inf" if low is None else f"{low:g}"
        high_txt = "inf" if high is None else f"{high:g}"
        raise ValueError(
            f"Parameter '{name}' must lie in [{low_txt}, {high_txt}]. For a sampled "
            "parameter, bound the distribution (for example 'min'/'max' on a normal)."
        )


def _simulate(years: int, values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Run the yearly recursion for arrays of parameter values of shape (n,).

    Returns arrays of shape (n, years): end-of-year area (ha) and annual
    burial and emission (Mg C yr-1).
    """
    n = values["initial_area_ha"].shape[0]
    burial_mg_ha = (
        burial_rate(values["accretion_cm_yr"], values["carbon_density_g_cm3"]) * G_M2_TO_MG_HA
    )
    growth = 1.0 + values["area_change_rate_per_yr"]
    susceptible = values["stock_Mg_ha"] * values["emission_fraction"]
    released_share = 1.0 - np.exp(-values["emission_rate_per_yr"])

    area = np.empty((n, years))
    burial = np.empty((n, years))
    emission = np.empty((n, years))
    area_prev = values["initial_area_ha"].astype(float)
    pool = np.zeros(n)
    for t in range(years):
        area_now = area_prev * growth
        burial[:, t] = burial_mg_ha * 0.5 * (area_prev + area_now)
        pool = pool + np.clip(area_prev - area_now, 0.0, None) * susceptible
        emission[:, t] = pool * released_share
        pool = pool - emission[:, t]
        area[:, t] = area_now
        area_prev = area_now
    return {"area_ha": area, "burial_Mg_C": burial, "emission_Mg_C": emission}


def project(years: int, parameters: Mapping[str, float]) -> pd.DataFrame:
    """Deterministic yearly projection of burial, emission and net CO2e.

    Parameters
    ----------
    years:
        Number of years to project (integer >= 1).
    parameters:
        Mapping with the keys

        ``accretion_cm_yr`` (required, >= 0)
            Vertical accretion rate, cm yr-1.
        ``carbon_density_g_cm3`` (required, >= 0)
            Soil carbon density of the accreting sediment, g C cm-3.
        ``initial_area_ha`` (required, >= 0)
            Habitat area at the start of year 1, ha.
        ``area_change_rate_per_yr`` (default 0, >= -1)
            Fractional area change per year; -0.01 is a 1 % yr-1 loss.
        ``stock_Mg_ha`` (default 0)
            Soil carbon stock of converted area, Mg C ha-1.
        ``emission_fraction`` (default 0, in [0, 1])
            Assumed fraction of ``stock_Mg_ha`` eventually emitted from
            converted area.
        ``emission_rate_per_yr`` (default 0, >= 0)
            Assumed first-order release constant ``k``, yr-1.

    Returns
    -------
    DataFrame with one row per year: ``year``, ``area_ha`` (end of year),
    ``burial_Mg_C``, ``emission_Mg_C``, ``net_Mg_C``, their cumulative sums
    and ``cumulative_net_CO2e_Mg`` (= cumulative net C * 44/12).
    """
    years = _check_years(years)
    _check_parameters(parameters)
    values: dict[str, np.ndarray] = {}
    for name in PARAMETER_NAMES:
        raw = parameters.get(name, 0.0)
        if isinstance(raw, bool) or not isinstance(raw, Real):
            raise ValueError(f"Parameter '{name}' must be a single number in project().")
        values[name] = np.array([float(raw)])
        _check_bounds(name, values[name])

    sim = _simulate(years, values)
    burial = sim["burial_Mg_C"][0]
    emission = sim["emission_Mg_C"][0]
    net = burial - emission
    return pd.DataFrame(
        {
            "year": np.arange(1, years + 1),
            "area_ha": sim["area_ha"][0],
            "burial_Mg_C": burial,
            "emission_Mg_C": emission,
            "net_Mg_C": net,
            "cumulative_burial_Mg_C": np.cumsum(burial),
            "cumulative_emission_Mg_C": np.cumsum(emission),
            "cumulative_net_Mg_C": np.cumsum(net),
            "cumulative_net_CO2e_Mg": np.cumsum(net) * C_TO_CO2,
        }
    )


def _spec_number(spec: Mapping[str, Any], key: str, name: str) -> float:
    if key not in spec:
        raise ValueError(f"Distribution for '{name}' needs the key '{key}'.")
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"'{key}' of the distribution for '{name}' must be a finite number.")
    return float(value)


def sample_parameter(
    name: str, spec: float | Mapping[str, Any], n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw ``n_draws`` values of one parameter.

    ``spec`` is either a number (constant) or a mapping with a ``dist`` key:

    ``{"dist": "normal", "mean": m, "sd": s, "min": a, "max": b}``
        Normal distribution; optional ``min``/``max`` truncate it (sampled
        exactly from the truncated normal, not clipped).
    ``{"dist": "lognormal", "mean": m, "sd": s}``
        Lognormal with *arithmetic* mean ``m`` and standard deviation ``s``;
        internally ``sigma^2 = ln(1 + s^2/m^2)`` and ``mu = ln(m) - sigma^2/2``.
    ``{"dist": "uniform", "min": a, "max": b}``
    ``{"dist": "triangular", "min": a, "mode": c, "max": b}``
    """
    if isinstance(spec, Mapping):
        dist = spec.get("dist")
        if dist == "normal":
            mean, sd = _spec_number(spec, "mean", name), _spec_number(spec, "sd", name)
            if sd <= 0:
                raise ValueError(f"'sd' of the distribution for '{name}' must be > 0.")
            low = _spec_number(spec, "min", name) if "min" in spec else -np.inf
            high = _spec_number(spec, "max", name) if "max" in spec else np.inf
            if low >= high:
                raise ValueError(f"Distribution for '{name}' needs min < max.")
            draws = stats.truncnorm.rvs(
                (low - mean) / sd, (high - mean) / sd, loc=mean, scale=sd,
                size=n_draws, random_state=rng,
            )
        elif dist == "lognormal":
            mean, sd = _spec_number(spec, "mean", name), _spec_number(spec, "sd", name)
            if mean <= 0 or sd <= 0:
                raise ValueError(f"Lognormal for '{name}' needs mean > 0 and sd > 0.")
            sigma2 = np.log1p((sd / mean) ** 2)
            draws = rng.lognormal(np.log(mean) - 0.5 * sigma2, np.sqrt(sigma2), n_draws)
        elif dist == "uniform":
            low, high = _spec_number(spec, "min", name), _spec_number(spec, "max", name)
            if low >= high:
                raise ValueError(f"Distribution for '{name}' needs min < max.")
            draws = rng.uniform(low, high, n_draws)
        elif dist == "triangular":
            low = _spec_number(spec, "min", name)
            mode = _spec_number(spec, "mode", name)
            high = _spec_number(spec, "max", name)
            if not (low <= mode <= high and low < high):
                raise ValueError(f"Triangular for '{name}' needs min <= mode <= max, min < max.")
            draws = rng.triangular(low, mode, high, n_draws)
        else:
            raise ValueError(
                f"Distribution for '{name}' has dist={dist!r}; allowed: {list(DISTRIBUTIONS)}"
            )
    elif isinstance(spec, bool) or not isinstance(spec, Real):
        raise ValueError(f"Parameter '{name}' must be a number or a distribution mapping.")
    else:
        draws = np.full(n_draws, float(spec))
    draws = np.asarray(draws, dtype=float)
    _check_bounds(name, draws)
    return draws


@dataclass(frozen=True)
class MonteCarloResult:
    """Result of :func:`monte_carlo`.

    Attributes
    ----------
    yearly:
        Per-year quantiles of cumulative net CO2e (Mg CO2e): columns
        ``year``, ``p05``, ``median``, ``p95``, ``mean``.
    final_draws:
        Cumulative net CO2e (Mg CO2e) at the final year for every draw.
    summary:
        ``n_draws``, ``seed``, ``years`` and the final-year ``p05``,
        ``median``, ``p95`` and ``mean``.
    """

    yearly: pd.DataFrame
    final_draws: np.ndarray
    summary: dict[str, Any]


def monte_carlo(
    years: int,
    parameters: Mapping[str, float | Mapping[str, Any]],
    n_draws: int = 5000,
    seed: int | None = None,
) -> MonteCarloResult:
    """Propagate input uncertainty to cumulative net CO2e by Monte Carlo.

    Each parameter is a constant or a distribution (see
    :func:`sample_parameter`).  Parameters are sampled independently, in the
    order of :data:`PARAMETER_NAMES`, from ``numpy.random.default_rng(seed)``;
    the same seed therefore reproduces the same result.  The yearly recursion
    of :func:`project` is evaluated for every draw and the 5th, 50th and 95th
    percentiles of cumulative net CO2e are reported.
    """
    years = _check_years(years)
    _check_parameters(parameters)
    if isinstance(n_draws, bool) or int(n_draws) != n_draws or int(n_draws) < 2:
        raise ValueError("n_draws must be an integer >= 2.")
    n_draws = int(n_draws)
    rng = np.random.default_rng(seed)
    values = {
        name: sample_parameter(name, parameters.get(name, 0.0), n_draws, rng)
        for name in PARAMETER_NAMES
    }
    sim = _simulate(years, values)
    cumulative = np.cumsum(sim["burial_Mg_C"] - sim["emission_Mg_C"], axis=1) * C_TO_CO2
    p05, median, p95 = np.percentile(cumulative, [5, 50, 95], axis=0)
    yearly = pd.DataFrame(
        {
            "year": np.arange(1, years + 1),
            "p05": p05,
            "median": median,
            "p95": p95,
            "mean": cumulative.mean(axis=0),
        }
    )
    final = cumulative[:, -1]
    summary = {
        "years": years,
        "n_draws": n_draws,
        "seed": seed,
        "cumulative_net_CO2e_Mg_p05": float(p05[-1]),
        "cumulative_net_CO2e_Mg_median": float(median[-1]),
        "cumulative_net_CO2e_Mg_p95": float(p95[-1]),
        "cumulative_net_CO2e_Mg_mean": float(final.mean()),
    }
    return MonteCarloResult(yearly=yearly, final_draws=final, summary=summary)
