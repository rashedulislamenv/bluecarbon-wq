"""Soil organic carbon stock accounting from sediment core intervals.

Equations and units
-------------------
For each depth interval *i* of a core::

    carbon density   rho_C,i = BD_i * OC_i / 100           [g C cm-3]
    interval stock   S_i     = rho_C,i * h_i * 100         [Mg C ha-1]

where ``BD`` is dry bulk density (g cm-3), ``OC`` is organic carbon content
(percent of dry mass) and ``h`` is the interval thickness (cm) lying above
the reference depth.  The factor 100 is the unit conversion

    1 g C cm-2 = 1e8 g C ha-1 = 100 Mg C ha-1

(1 ha = 1e8 cm2, 1 Mg = 1e6 g).

The core stock is the sum of the interval stocks down to a reference depth
(default 100 cm).  Unsampled depth is never filled silently:

* gaps between intervals (and between the surface and the first interval)
  are reported in ``gap_cm`` and only filled when ``gap_fill="interpolate"``;
* cores that stop above the reference depth are reported with
  ``shortfall_cm`` and only extended when ``extrapolate=True``.

Carbon is converted to CO2-equivalent with the molar mass ratio 44/12.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

REQUIRED_COLUMNS: tuple[str, ...] = (
    "core_id",
    "depth_top_cm",
    "depth_bottom_cm",
    "dry_bulk_density_g_cm3",
    "organic_carbon_pct",
)
NUMERIC_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS[1:]
SITE_COLUMN = "site_id"
DEFAULT_SITE = "all"

#: 1 g C cm-2 expressed in Mg C ha-1.
G_CM2_TO_MG_HA = 100.0
#: Mass of CO2 per unit mass of carbon (molar masses 44 and 12 g mol-1).
C_TO_CO2 = 44.0 / 12.0

GAP_FILL_METHODS: tuple[str, ...] = ("none", "interpolate")

_TOL = 1e-9


def carbon_density(
    dry_bulk_density_g_cm3: float | np.ndarray | pd.Series,
    organic_carbon_pct: float | np.ndarray | pd.Series,
) -> np.ndarray:
    """Return soil carbon density ``BD * OC / 100`` in g C cm-3.

    Parameters
    ----------
    dry_bulk_density_g_cm3:
        Dry bulk density in g cm-3; must be > 0.
    organic_carbon_pct:
        Organic carbon content in percent of dry mass; must be in [0, 100].
    """
    bd = np.asarray(dry_bulk_density_g_cm3, dtype=float)
    oc = np.asarray(organic_carbon_pct, dtype=float)
    if np.any(~np.isfinite(bd)) or np.any(~np.isfinite(oc)):
        raise ValueError("Bulk density and organic carbon must be finite numbers.")
    if np.any(bd <= 0):
        raise ValueError("Dry bulk density must be greater than 0 g/cm3.")
    if np.any((oc < 0) | (oc > 100)):
        raise ValueError("Organic carbon must be between 0 and 100 percent.")
    return bd * oc / 100.0


def validate_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Check a core-interval table and return it sorted by core and depth.

    Raises ``ValueError`` for missing columns, non-numeric or missing values,
    negative depths, intervals with ``depth_bottom_cm <= depth_top_cm``,
    overlapping intervals within a core, or a core assigned to more than one
    site.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Core table is missing required column(s): {missing}")
    if df.empty:
        raise ValueError("Core table contains no rows.")
    out = df.copy()
    if out["core_id"].isna().any():
        raise ValueError("core_id contains missing values.")
    out["core_id"] = out["core_id"].astype(str)
    for col in NUMERIC_COLUMNS:
        try:
            out[col] = pd.to_numeric(out[col])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Column '{col}' must be numeric: {exc}") from exc
        if out[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values.")
    if (out["depth_top_cm"] < 0).any():
        raise ValueError("depth_top_cm must be >= 0.")
    if (out["depth_bottom_cm"] <= out["depth_top_cm"]).any():
        raise ValueError("Each interval needs depth_bottom_cm > depth_top_cm.")
    carbon_density(out["dry_bulk_density_g_cm3"], out["organic_carbon_pct"])

    out = out.sort_values(["core_id", "depth_top_cm"], kind="stable").reset_index(drop=True)
    for core_id, group in out.groupby("core_id", sort=False):
        tops = group["depth_top_cm"].to_numpy()
        bottoms = group["depth_bottom_cm"].to_numpy()
        if np.any(tops[1:] < bottoms[:-1] - _TOL):
            raise ValueError(f"Core '{core_id}' has overlapping depth intervals.")
        if SITE_COLUMN in out.columns and group[SITE_COLUMN].nunique(dropna=False) > 1:
            raise ValueError(f"Core '{core_id}' is assigned to more than one site.")
    if SITE_COLUMN in out.columns:
        if out[SITE_COLUMN].isna().any():
            raise ValueError("site_id contains missing values.")
        out[SITE_COLUMN] = out[SITE_COLUMN].astype(str)
    return out


def _check_reference_depth(reference_depth_cm: float) -> float:
    ref = float(reference_depth_cm)
    if not np.isfinite(ref) or ref <= 0:
        raise ValueError("reference_depth_cm must be a positive number.")
    return ref


def interval_stocks(df: pd.DataFrame, reference_depth_cm: float = 100.0) -> pd.DataFrame:
    """Return the interval table with carbon density and interval stocks.

    Added columns:

    ``carbon_density_g_cm3``
        ``BD * OC / 100``.
    ``thickness_in_reference_cm``
        Part of the interval thickness lying above ``reference_depth_cm``
        (intervals straddling the reference depth are truncated; deeper
        intervals get 0).
    ``stock_Mg_ha``
        ``carbon_density * thickness_in_reference * 100`` in Mg C ha-1.
    """
    ref = _check_reference_depth(reference_depth_cm)
    out = validate_intervals(df)
    out["carbon_density_g_cm3"] = carbon_density(
        out["dry_bulk_density_g_cm3"], out["organic_carbon_pct"]
    )
    top = out["depth_top_cm"].clip(upper=ref)
    bottom = out["depth_bottom_cm"].clip(upper=ref)
    out["thickness_in_reference_cm"] = bottom - top
    out["stock_Mg_ha"] = (
        out["carbon_density_g_cm3"] * out["thickness_in_reference_cm"] * G_CM2_TO_MG_HA
    )
    return out


def core_stocks(
    df: pd.DataFrame,
    reference_depth_cm: float = 100.0,
    gap_fill: str = "none",
    extrapolate: bool = False,
) -> pd.DataFrame:
    """Integrate each core to the reference depth.

    Parameters
    ----------
    df:
        Interval table with the columns in :data:`REQUIRED_COLUMNS` and an
        optional ``site_id`` column.
    reference_depth_cm:
        Depth to which stocks are reported (cm), default 100 cm.
    gap_fill:
        ``"none"`` (default): unsampled gaps contribute nothing and the
        stock is a measured-only lower bound.  ``"interpolate"``: a gap
        between two intervals is assigned the mean of their carbon
        densities; a gap between the surface and the first interval is
        assigned the carbon density of the first interval.
    extrapolate:
        If ``True``, a core that ends above the reference depth is extended
        to the reference depth using the carbon density of its deepest
        interval.  This is an assumption, not a measurement, and is flagged
        in the ``extrapolated`` column.

    Returns
    -------
    DataFrame with one row per core:

    ``sampled_depth_cm``
        Bottom of the deepest interval, capped at the reference depth.
    ``measured_thickness_cm``
        Total sampled thickness above the reference depth.
    ``gap_cm``
        Unsampled thickness above ``sampled_depth_cm``.
    ``shortfall_cm``
        ``reference_depth_cm - sampled_depth_cm``.
    ``measured_stock_Mg_ha``, ``gap_filled_stock_Mg_ha``,
    ``extrapolated_stock_Mg_ha``
        Stock components in Mg C ha-1.
    ``stock_Mg_ha``
        Sum of the three components.
    ``stock_CO2e_Mg_ha``
        ``stock_Mg_ha * 44/12``.
    ``reaches_reference_depth``, ``gap_filled``, ``extrapolated``
        Flags describing how the value was obtained.
    ``complete_to_reference``
        ``True`` when ``stock_Mg_ha`` represents the whole reference depth
        (by measurement, gap filling and/or extrapolation).
    """
    if gap_fill not in GAP_FILL_METHODS:
        raise ValueError(f"gap_fill must be one of {GAP_FILL_METHODS}, got '{gap_fill}'.")
    ref = _check_reference_depth(reference_depth_cm)
    table = interval_stocks(df, ref)
    has_site = SITE_COLUMN in table.columns

    rows: list[dict[str, object]] = []
    for core_id, group in table.groupby("core_id", sort=False):
        inside = group[group["depth_top_cm"] < ref - _TOL]
        if inside.empty:
            raise ValueError(
                f"Core '{core_id}' has no interval above the reference depth of {ref:g} cm."
            )
        top = inside["depth_top_cm"].to_numpy()
        bottom = np.minimum(inside["depth_bottom_cm"].to_numpy(), ref)
        density = inside["carbon_density_g_cm3"].to_numpy()

        surface_gap = float(top[0])
        internal_gaps = np.clip(top[1:] - bottom[:-1], 0.0, None)
        gap_cm = surface_gap + float(internal_gaps.sum())
        sampled_depth = float(bottom[-1])
        shortfall = max(ref - sampled_depth, 0.0)

        measured = float(inside["stock_Mg_ha"].sum())
        gap_stock = 0.0
        if gap_fill == "interpolate":
            gap_stock = G_CM2_TO_MG_HA * (
                density[0] * surface_gap
                + float(np.sum(0.5 * (density[:-1] + density[1:]) * internal_gaps))
            )
        extrapolated_stock = G_CM2_TO_MG_HA * density[-1] * shortfall if extrapolate else 0.0
        total = measured + gap_stock + extrapolated_stock

        has_gap = gap_cm > _TOL
        is_short = shortfall > _TOL
        gap_filled = has_gap and gap_fill == "interpolate"
        was_extrapolated = is_short and extrapolate
        row: dict[str, object] = {"core_id": core_id}
        if has_site:
            row[SITE_COLUMN] = inside[SITE_COLUMN].iloc[0]
        row.update(
            {
                "n_intervals": int(len(inside)),
                "sampled_depth_cm": sampled_depth,
                "measured_thickness_cm": float(np.sum(bottom - top)),
                "gap_cm": gap_cm,
                "shortfall_cm": shortfall,
                "measured_stock_Mg_ha": measured,
                "gap_filled_stock_Mg_ha": float(gap_stock),
                "extrapolated_stock_Mg_ha": float(extrapolated_stock),
                "stock_Mg_ha": float(total),
                "stock_CO2e_Mg_ha": float(total) * C_TO_CO2,
                "reaches_reference_depth": not is_short,
                "gap_filled": gap_filled,
                "extrapolated": was_extrapolated,
                "complete_to_reference": (not has_gap or gap_filled)
                and (not is_short or was_extrapolated),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def site_summary(
    cores: pd.DataFrame,
    confidence: float = 0.95,
    area_ha: float | Mapping[str, float] | None = None,
    complete_only: bool = False,
) -> pd.DataFrame:
    """Summarise core stocks per site.

    For the ``n`` cores of a site with stocks ``x_j`` (Mg C ha-1)::

        mean = sum(x_j) / n
        sd   = sample standard deviation (n - 1 denominator)
        se   = sd / sqrt(n)
        CI   = mean +/- t(1 - alpha/2, n - 1) * se

    The interval uses Student's t distribution and treats cores as
    independent random samples of the site.  With a single core the standard
    error and interval are reported as NaN.

    Parameters
    ----------
    cores:
        Output of :func:`core_stocks`.  Without a ``site_id`` column all
        cores are treated as one site named ``"all"``.
    confidence:
        Confidence level of the interval, default 0.95.
    area_ha:
        Habitat area in hectares, either a single number applied to every
        site or a mapping ``{site_id: area_ha}``.  When given, totals
        ``mean * area`` are added in Mg C and Mg CO2e; the interval is scaled
        by the same factor (area is treated as exactly known).
    complete_only:
        If ``True``, cores whose stock does not represent the whole
        reference depth (``complete_to_reference`` is ``False``) are left out
        of the statistics.  They are always counted in
        ``n_cores_incomplete``.
    """
    needed = {"core_id", "stock_Mg_ha", "complete_to_reference"}
    if not needed.issubset(cores.columns):
        raise ValueError("cores must be the table returned by core_stocks().")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1 (exclusive).")

    data = cores.copy()
    if SITE_COLUMN not in data.columns:
        data[SITE_COLUMN] = DEFAULT_SITE

    rows: list[dict[str, object]] = []
    for site, group in data.groupby(SITE_COLUMN, sort=True):
        complete = group["complete_to_reference"].astype(bool)
        n_incomplete = int((~complete).sum())
        used = group[complete] if complete_only else group
        values = used["stock_Mg_ha"].to_numpy(dtype=float)
        n = int(values.size)
        mean = float(values.mean()) if n else float("nan")
        if n > 1:
            sd = float(values.std(ddof=1))
            se = sd / np.sqrt(n)
            half = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1)) * se
        else:
            sd = se = half = float("nan")
        row: dict[str, object] = {
            SITE_COLUMN: site,
            "n_cores": n,
            "n_cores_incomplete": n_incomplete,
            "mean_stock_Mg_ha": mean,
            "sd_Mg_ha": sd,
            "se_Mg_ha": se,
            "ci_low_Mg_ha": mean - half,
            "ci_high_Mg_ha": mean + half,
            "mean_CO2e_Mg_ha": mean * C_TO_CO2,
        }
        if area_ha is not None:
            area = _site_area(area_ha, str(site))
            row.update(
                {
                    "area_ha": area,
                    "total_stock_Mg": mean * area,
                    "total_ci_low_Mg": (mean - half) * area,
                    "total_ci_high_Mg": (mean + half) * area,
                    "total_CO2e_Mg": mean * area * C_TO_CO2,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _site_area(area_ha: float | Mapping[str, float], site: str) -> float:
    """Look up and validate the habitat area (ha) for one site."""
    if isinstance(area_ha, Mapping):
        if site not in area_ha:
            raise ValueError(f"No area supplied for site '{site}'.")
        area = float(area_ha[site])
    else:
        area = float(area_ha)
    if not np.isfinite(area) or area < 0:
        raise ValueError(f"Area for site '{site}' must be a non-negative number of hectares.")
    return area
