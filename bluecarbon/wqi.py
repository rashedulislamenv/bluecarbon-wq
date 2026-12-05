"""CCME Water Quality Index (CCME WQI 1.0).

Implements the index of the Canadian Council of Ministers of the
Environment (2001), "Canadian water quality guidelines for the protection of
aquatic life: CCME Water Quality Index 1.0, Technical Report".

Equations
---------
A *test* is one measured value of one variable that has an objective; a test
*fails* when the value does not meet the objective::

    F1 (scope)     = failed variables / total variables * 100
    F2 (frequency) = failed tests / total tests * 100

    excursion_i = failed value / objective - 1    (value must not exceed objective)
    excursion_i = objective / failed value - 1    (value must not fall below objective)

    nse = sum(excursion_i) / total tests
    F3 (amplitude) = nse / (0.01 * nse + 0.01)

    CCME WQI = 100 - sqrt(F1^2 + F2^2 + F3^2) / 1.732

A range objective (for example pH between a minimum and a maximum) counts
as one test per measurement; the excursion is computed against whichever
bound is violated.  The index is dimensionless (0-100).  Categories:
Excellent 95-100, Good 80-94, Fair 65-79, Marginal 45-64, Poor 0-44.

Objectives are always supplied by the user; this module contains no
guideline values.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Divisor used by CCME (2001) to scale the vector length to 0-100.
CCME_DIVISOR = 1.732
#: CCME (2001) recommends at least this many variables ...
MIN_VARIABLES = 4
#: ... each sampled at least this many times.
MIN_SAMPLES = 4
PERIODS: tuple[str, ...] = ("none", "year", "quarter", "month")
LAYOUTS: tuple[str, ...] = ("auto", "long", "wide")

#: Lower bound of each category, checked from best to worst.
CATEGORY_LOWER_BOUNDS: tuple[tuple[float, str], ...] = (
    (95.0, "Excellent"),
    (80.0, "Good"),
    (65.0, "Fair"),
    (45.0, "Marginal"),
    (0.0, "Poor"),
)


class MinimumDataWarning(UserWarning):
    """Raised as a warning when the CCME minimum data recommendation is not met."""


class ObjectiveCoverageWarning(UserWarning):
    """Raised as a warning when variables and objectives do not match up."""


@dataclass(frozen=True)
class Objective:
    """Water-quality objective of one variable.

    ``minimum`` is the value the variable must not fall below, ``maximum``
    the value it must not exceed; either may be ``None`` but not both.
    """

    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.minimum is None and self.maximum is None:
            raise ValueError("An objective needs a 'min', a 'max' or both.")
        for label, bound in (("min", self.minimum), ("max", self.maximum)):
            if bound is None:
                continue
            if isinstance(bound, bool) or not isinstance(bound, Real):
                raise ValueError(f"Objective '{label}' must be a number.")
            if not np.isfinite(bound) or bound < 0:
                raise ValueError(f"Objective '{label}' must be a finite number >= 0.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("Objective 'min' must not exceed 'max'.")


def parse_objectives(data: Mapping[str, Any]) -> dict[str, Objective]:
    """Build objectives from a mapping.

    Accepts either ``{"objectives": {variable: {"min": .., "max": ..}}}``
    (other top-level keys such as a description are ignored) or the inner
    mapping directly.
    """
    inner = data.get("objectives", data)
    if not isinstance(inner, Mapping) or not inner:
        raise ValueError("Objectives must be a non-empty mapping of variable -> {min, max}.")
    objectives: dict[str, Objective] = {}
    for variable, spec in inner.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"Objective for '{variable}' must be a mapping with 'min'/'max'.")
        unknown = sorted(set(spec) - {"min", "max"})
        if unknown:
            raise ValueError(f"Objective for '{variable}' has unknown key(s): {unknown}")
        try:
            objectives[str(variable)] = Objective(spec.get("min"), spec.get("max"))
        except ValueError as exc:
            raise ValueError(f"Objective for '{variable}': {exc}") from exc
    return objectives


def load_objectives(path: str | Path) -> dict[str, Objective]:
    """Read objectives from a JSON file (see :func:`parse_objectives`)."""
    with open(path, encoding="utf-8") as handle:
        return parse_objectives(json.load(handle))


def excursions(values: np.ndarray | pd.Series, objective: Objective) -> np.ndarray:
    """Return the excursion of each value (0 where the objective is met).

    ``value / max - 1`` above a maximum, ``min / value - 1`` below a minimum.
    A value of exactly 0 below a minimum, or any positive value against a
    maximum of 0, gives an infinite excursion.  Negative values are rejected
    because the ratio-based excursion is not defined for them.
    """
    v = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(v)):
        raise ValueError("Values must be finite numbers.")
    if np.any(v < 0):
        raise ValueError(
            "Negative values are not supported: CCME excursions are ratios to the objective."
        )
    result = np.zeros(v.shape)
    with np.errstate(divide="ignore"):
        if objective.maximum is not None:
            over = v > objective.maximum
            result[over] = v[over] / objective.maximum - 1.0
        if objective.minimum is not None:
            under = v < objective.minimum
            result[under] = objective.minimum / v[under] - 1.0
    return result


def categorize(wqi: float) -> str:
    """Return the CCME category of an index value.

    The unrounded index is compared with the lower bound of each category
    (>= 95 Excellent, >= 80 Good, >= 65 Fair, >= 45 Marginal, else Poor).
    """
    if not 0.0 <= wqi <= 100.0:
        raise ValueError("The index must be between 0 and 100.")
    return next(name for lower, name in CATEGORY_LOWER_BOUNDS if wqi >= lower)


def ccme_wqi(data: pd.DataFrame, objectives: Mapping[str, Objective]) -> dict[str, Any]:
    """Compute the CCME WQI for one set of samples.

    Parameters
    ----------
    data:
        Long table with columns ``variable`` and ``value``.  Variables
        without an objective are ignored.
    objectives:
        Mapping of variable name to :class:`Objective`.

    Returns
    -------
    Dictionary with ``n_variables``, ``n_tests``, ``n_failed_variables``,
    ``n_failed_tests``, ``F1``, ``F2``, ``nse``, ``F3``, ``wqi``,
    ``category``, ``min_samples_per_variable`` and ``meets_minimum_data``
    (at least 4 variables, each sampled at least 4 times).

    The index is floored at 0: because CCME divides by 1.732 rather than
    sqrt(3), the formula gives about -0.003 when F1 = F2 = F3 = 100.
    """
    if not {"variable", "value"}.issubset(data.columns):
        raise ValueError("data needs the columns 'variable' and 'value'.")
    used = data[data["variable"].isin(list(objectives))]
    if used.empty:
        raise ValueError("None of the variables in the data has an objective.")

    n_tests = 0
    n_failed_tests = 0
    n_failed_variables = 0
    excursion_sum = 0.0
    counts: list[int] = []
    for variable, group in used.groupby("variable", sort=True):
        exc = excursions(group["value"].to_numpy(dtype=float), objectives[str(variable)])
        failed = int(np.count_nonzero(exc > 0))
        counts.append(int(exc.size))
        n_tests += int(exc.size)
        n_failed_tests += failed
        n_failed_variables += int(failed > 0)
        excursion_sum += float(exc.sum())

    n_variables = len(counts)
    f1 = 100.0 * n_failed_variables / n_variables
    f2 = 100.0 * n_failed_tests / n_tests
    nse = excursion_sum / n_tests
    f3 = 100.0 if np.isinf(nse) else nse / (0.01 * nse + 0.01)
    wqi = max(100.0 - np.sqrt(f1**2 + f2**2 + f3**2) / CCME_DIVISOR, 0.0)
    return {
        "n_variables": n_variables,
        "n_tests": n_tests,
        "n_failed_variables": n_failed_variables,
        "n_failed_tests": n_failed_tests,
        "F1": f1,
        "F2": f2,
        "nse": nse,
        "F3": f3,
        "wqi": float(wqi),
        "category": categorize(float(wqi)),
        "min_samples_per_variable": min(counts),
        "meets_minimum_data": n_variables >= MIN_VARIABLES and min(counts) >= MIN_SAMPLES,
    }


def to_long(
    df: pd.DataFrame,
    station_col: str = "station",
    date_col: str = "date",
    layout: str = "auto",
) -> pd.DataFrame:
    """Return sampling results as a long table: station, date, variable, value.

    ``layout="long"`` expects columns ``variable`` and ``value``;
    ``layout="wide"`` expects one column per variable; ``"auto"`` picks long
    when both ``variable`` and ``value`` columns exist.  Rows with a missing
    value are dropped (a missing value is not a test).  The date column is
    optional and only needed for per-period indices.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got '{layout}'.")
    if station_col not in df.columns:
        raise ValueError(f"Station column '{station_col}' not found in the data.")
    is_long = {"variable", "value"}.issubset(df.columns)
    if layout == "long" and not is_long:
        raise ValueError("Long layout needs the columns 'variable' and 'value'.")
    has_date = date_col in df.columns
    id_cols = [station_col, date_col] if has_date else [station_col]

    if is_long and layout != "wide":
        long = df[[*id_cols, "variable", "value"]].copy()
    else:
        value_cols = [c for c in df.columns if c not in id_cols]
        if not value_cols:
            raise ValueError("Wide layout needs at least one variable column.")
        long = df.melt(id_vars=id_cols, value_vars=value_cols, var_name="variable",
                       value_name="value")
    long = long.rename(columns={station_col: "station", date_col: "date"})
    if long["station"].isna().any():
        raise ValueError("The station column contains missing values.")
    long["station"] = long["station"].astype(str)
    long["variable"] = long["variable"].astype(str)
    try:
        long["value"] = pd.to_numeric(long["value"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Measured values must be numeric: {exc}") from exc
    long = long.dropna(subset=["value"]).reset_index(drop=True)
    if has_date:
        try:
            long["date"] = pd.to_datetime(long["date"])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Could not parse the date column: {exc}") from exc
        if long["date"].isna().any():
            raise ValueError("The date column contains missing values.")
    return long


def _period_labels(dates: pd.Series, period: str) -> pd.Series:
    if period == "year":
        return dates.dt.year.astype(str)
    if period == "quarter":
        return dates.dt.year.astype(str) + "Q" + dates.dt.quarter.astype(str)
    return dates.dt.strftime("%Y-%m")


def wqi_table(
    df: pd.DataFrame,
    objectives: Mapping[str, Objective],
    period: str = "none",
    station_col: str = "station",
    date_col: str = "date",
    layout: str = "auto",
) -> pd.DataFrame:
    """Compute the CCME WQI per station and, optionally, per period.

    Parameters
    ----------
    df:
        Sampling results in long or wide layout (see :func:`to_long`).
    objectives:
        Mapping of variable name to :class:`Objective`.
    period:
        ``"none"`` (one index per station over all dates), ``"year"``,
        ``"quarter"`` or ``"month"``.  Splitting by period reduces the number
        of samples per index.

    Returns
    -------
    DataFrame with columns ``station``, ``period`` and the fields returned
    by :func:`ccme_wqi`.

    Warns
    -----
    ObjectiveCoverageWarning
        If variables in the data have no objective (they are ignored) or
        objectives have no data.
    MinimumDataWarning
        If any index is based on fewer than 4 variables or on a variable
        sampled fewer than 4 times; such rows have
        ``meets_minimum_data == False``.
    """
    if period not in PERIODS:
        raise ValueError(f"period must be one of {PERIODS}, got '{period}'.")
    if not objectives:
        raise ValueError("At least one objective is required.")
    long = to_long(df, station_col, date_col, layout)
    if period == "none":
        long["period"] = "all"
    else:
        if "date" not in long.columns:
            raise ValueError(f"period='{period}' needs the date column '{date_col}'.")
        long["period"] = _period_labels(long["date"], period)

    in_data = set(long["variable"])
    without_objective = sorted(in_data - set(objectives))
    without_data = sorted(set(objectives) - in_data)
    if without_objective:
        warnings.warn(
            f"Ignored variable(s) without an objective: {without_objective}",
            ObjectiveCoverageWarning,
            stacklevel=2,
        )
    if without_data:
        warnings.warn(
            f"Objective(s) without any data: {without_data}",
            ObjectiveCoverageWarning,
            stacklevel=2,
        )

    rows: list[dict[str, Any]] = []
    for (station, label), group in long.groupby(["station", "period"], sort=True):
        if not group["variable"].isin(list(objectives)).any():
            continue
        rows.append({"station": station, "period": label, **ccme_wqi(group, objectives)})
    if not rows:
        raise ValueError("None of the variables in the data has an objective.")
    table = pd.DataFrame(rows)

    n_below = int((~table["meets_minimum_data"]).sum())
    if n_below:
        warnings.warn(
            f"{n_below} of {len(table)} index value(s) are based on fewer than "
            f"{MIN_VARIABLES} variables or on a variable sampled fewer than {MIN_SAMPLES} "
            "times, which is below the CCME (2001) minimum data recommendation.",
            MinimumDataWarning,
            stacklevel=2,
        )
    return table
