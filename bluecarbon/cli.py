"""Command-line interface: ``python -m bluecarbon.cli <tool> ...``.

Tools: ``stock``, ``sequester``, ``predict`` (``cv``, ``train``, ``apply``)
and ``wqi``.  Tables are read from CSV; results are written as CSV, or as
JSON when the output file name ends in ``.json``.  Without an output file
the main result table is printed to standard output as CSV.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from . import __version__, predict, sequester, stock, wqi


def _read_csv(path: str) -> pd.DataFrame:
    if not Path(path).is_file():
        raise ValueError(f"Input file not found: {path}")
    return pd.read_csv(path)


def _read_json(path: str) -> Any:
    if not Path(path).is_file():
        raise ValueError(f"Input file not found: {path}")
    with open(path, encoding="utf-8") as handle:
        try:
            return json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc


def _write_table(df: pd.DataFrame, path: str | None, decimals: int | None = None) -> None:
    """Write a table to ``path`` (CSV, or JSON records for ``.json``) or stdout.

    With ``decimals`` set, floating-point columns are rounded before writing.
    """
    if decimals is not None:
        if decimals < 0:
            raise ValueError("--decimals must be >= 0.")
        df = df.round(decimals)
    if path is None:
        sys.stdout.write(df.to_csv(index=False, lineterminator="\n"))
    elif path.lower().endswith(".json"):
        df.to_json(path, orient="records", indent=2, date_format="iso")
    else:
        df.to_csv(path, index=False)


def _write_json(data: dict[str, Any], path: str | None) -> None:
    text = json.dumps(data, indent=2)
    if path is None:
        sys.stdout.write(text + "\n")
    else:
        Path(path).write_text(text + "\n", encoding="utf-8")


def _run_stock(args: argparse.Namespace) -> None:
    df = _read_csv(args.input)
    area: Any = args.area_ha
    if args.areas_json is not None:
        area = _read_json(args.areas_json)
        if not isinstance(area, dict):
            raise ValueError("--areas-json must contain a JSON object {site_id: area_ha}.")
    if args.intervals_out:
        _write_table(stock.interval_stocks(df, args.reference_depth_cm), args.intervals_out,
                     args.decimals)
    cores = stock.core_stocks(df, args.reference_depth_cm, args.gap_fill, args.extrapolate)
    if args.cores_out:
        _write_table(cores, args.cores_out, args.decimals)
    summary = stock.site_summary(cores, args.confidence, area, args.complete_only)
    _write_table(summary, args.output, args.decimals)


def _run_sequester(args: argparse.Namespace) -> None:
    scenario = _read_json(args.scenario)
    if not isinstance(scenario, dict) or "years" not in scenario or "parameters" not in scenario:
        raise ValueError("The scenario JSON needs the keys 'years' and 'parameters'.")
    years, parameters = scenario["years"], scenario["parameters"]
    uncertainty = scenario.get("uncertainty", {})
    if not isinstance(parameters, dict) or not isinstance(uncertainty, dict):
        raise ValueError("'parameters' and 'uncertainty' must be JSON objects.")
    projection = sequester.project(years, parameters)
    if args.draws > 0:
        result = sequester.monte_carlo(years, {**parameters, **uncertainty}, args.draws, args.seed)
        if args.mc_output:
            _write_table(result.yearly, args.mc_output, args.decimals)
        _write_json(result.summary, args.summary_json)
    elif args.mc_output or args.summary_json:
        raise ValueError("--mc-output and --summary-json need --draws greater than 0.")
    if args.output or args.draws == 0:
        _write_table(projection, args.output, args.decimals)


def _run_predict_cv(args: argparse.Namespace) -> None:
    result = predict.cross_validate_grouped(
        _read_csv(args.data),
        target=args.target,
        group=args.group,
        features=args.features,
        exclude=args.exclude,
        model=args.model,
        n_splits=args.splits,
        n_estimators=args.n_estimators,
        n_repeats=args.repeats,
        random_state=args.seed,
    )
    if args.folds_out:
        _write_table(result.folds, args.folds_out)
    if args.importance_out:
        _write_table(result.importance, args.importance_out)
    _write_json(result.summary, args.output)


def _run_predict_train(args: argparse.Namespace) -> None:
    bundle = predict.train(
        _read_csv(args.data),
        target=args.target,
        features=args.features,
        exclude=args.exclude,
        model=args.model,
        n_estimators=args.n_estimators,
        random_state=args.seed,
    )
    predict.save_model(bundle, args.model_out)
    info = {k: v for k, v in bundle.items() if k != "pipeline"}
    _write_json({"model_file": args.model_out, **info}, None)


def _run_predict_apply(args: argparse.Namespace) -> None:
    if not Path(args.model_file).is_file():
        raise ValueError(f"Model file not found: {args.model_file}")
    bundle = predict.load_model(args.model_file)
    data = _read_csv(args.data)
    data[f"predicted_{bundle['target']}"] = predict.predict(bundle, data)
    _write_table(data, args.output, args.decimals)


def _run_wqi(args: argparse.Namespace) -> None:
    objectives = wqi.parse_objectives(_read_json(args.objectives))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = wqi.wqi_table(
            _read_csv(args.input),
            objectives,
            period=args.period,
            station_col=args.station_col,
            date_col=args.date_col,
            layout=args.layout,
        )
    for item in caught:
        print(f"warning: {item.message}", file=sys.stderr)
    _write_table(table, args.output, args.decimals)


def _add_decimals_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--decimals", type=int, default=None,
                        help="round floating-point columns of output tables to this many "
                        "decimals (default: full precision)")


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, help="CSV with the target and covariates")
    parser.add_argument("--target", required=True, help="numeric column to predict")
    parser.add_argument("--features", nargs="+", default=None,
                        help="feature columns (default: all columns except target/excluded)")
    parser.add_argument("--exclude", nargs="+", default=[],
                        help="columns never used as features, e.g. row identifiers")
    parser.add_argument("--model", choices=predict.MODELS, default="rf",
                        help="rf = random forest, gb = gradient boosting (default: rf)")
    parser.add_argument("--n-estimators", type=int, default=300, help="number of trees")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one subcommand per tool."""
    parser = argparse.ArgumentParser(
        prog="bluecarbon",
        description="Screening tools for coastal blue carbon stocks, sequestration "
        "projection, soil-carbon prediction and the CCME Water Quality Index.",
    )
    parser.add_argument("--version", action="version", version=f"bluecarbon {__version__}")
    tools = parser.add_subparsers(dest="tool", required=True)

    p = tools.add_parser("stock", help="soil carbon stock from sediment core intervals")
    p.add_argument("--input", required=True,
                   help="CSV: core_id, depth_top_cm, depth_bottom_cm, dry_bulk_density_g_cm3, "
                   "organic_carbon_pct and optional site_id")
    p.add_argument("--reference-depth-cm", type=float, default=100.0,
                   help="depth to integrate to, cm (default: 100)")
    p.add_argument("--gap-fill", choices=stock.GAP_FILL_METHODS, default="none",
                   help="treatment of unsampled gaps (default: none)")
    p.add_argument("--extrapolate", action="store_true",
                   help="extend short cores to the reference depth with the carbon density "
                   "of the deepest interval (an assumption; flagged in the output)")
    p.add_argument("--complete-only", action="store_true",
                   help="leave cores that do not cover the reference depth out of site statistics")
    p.add_argument("--confidence", type=float, default=0.95,
                   help="confidence level of the site interval (default: 0.95)")
    area = p.add_mutually_exclusive_group()
    area.add_argument("--area-ha", type=float, default=None,
                      help="habitat area in ha applied to every site")
    area.add_argument("--areas-json", default=None, help="JSON object {site_id: area_ha}")
    p.add_argument("--intervals-out", default=None, help="write the per-interval table here")
    p.add_argument("--cores-out", default=None, help="write the per-core table here")
    p.add_argument("--output", default=None, help="site summary file (default: stdout)")
    _add_decimals_argument(p)
    p.set_defaults(func=_run_stock)

    p = tools.add_parser("sequester", help="projection of soil carbon accumulation")
    p.add_argument("--scenario", required=True,
                   help="JSON with 'years', 'parameters' and optional 'uncertainty'")
    p.add_argument("--draws", type=int, default=0,
                   help="Monte Carlo draws; 0 (default) runs the deterministic projection only")
    p.add_argument("--seed", type=int, default=None, help="random seed for Monte Carlo")
    p.add_argument("--output", default=None,
                   help="deterministic yearly projection file (stdout when --draws is 0)")
    p.add_argument("--mc-output", default=None, help="yearly Monte Carlo quantiles file")
    p.add_argument("--summary-json", default=None,
                   help="Monte Carlo summary file (default: stdout)")
    _add_decimals_argument(p)
    p.set_defaults(func=_run_sequester)

    p = tools.add_parser("predict", help="data-driven soil carbon density predictor")
    actions = p.add_subparsers(dest="action", required=True)
    q = actions.add_parser("cv", help="grouped K-fold cross-validation")
    _add_model_arguments(q)
    q.add_argument("--group", required=True, help="site column used to group folds")
    q.add_argument("--splits", type=int, default=5, help="number of folds (default: 5)")
    q.add_argument("--repeats", type=int, default=10,
                   help="permutation repeats per feature and fold (default: 10)")
    q.add_argument("--folds-out", default=None, help="write per-fold metrics here")
    q.add_argument("--importance-out", default=None, help="write permutation importance here")
    q.add_argument("--output", default=None, help="summary JSON file (default: stdout)")
    q.set_defaults(func=_run_predict_cv)
    q = actions.add_parser("train", help="fit on all rows and save the model")
    _add_model_arguments(q)
    q.add_argument("--model-out", required=True, help="joblib file to write")
    q.set_defaults(func=_run_predict_train)
    q = actions.add_parser("apply", help="predict for new sites with a saved model")
    q.add_argument("--model-file", required=True, help="joblib file written by 'predict train'")
    q.add_argument("--data", required=True, help="CSV with the feature columns")
    q.add_argument("--output", default=None, help="output file (default: stdout)")
    _add_decimals_argument(q)
    q.set_defaults(func=_run_predict_apply)

    p = tools.add_parser("wqi", help="CCME Water Quality Index")
    p.add_argument("--input", required=True, help="CSV of sampling results (long or wide)")
    p.add_argument("--objectives", required=True,
                   help="JSON {\"objectives\": {variable: {\"min\": x, \"max\": y}}}")
    p.add_argument("--layout", choices=wqi.LAYOUTS, default="auto",
                   help="table layout (default: auto)")
    p.add_argument("--period", choices=wqi.PERIODS, default="none",
                   help="also split the index by period (default: none)")
    p.add_argument("--station-col", default="station", help="station column (default: station)")
    p.add_argument("--date-col", default="date", help="date column (default: date)")
    p.add_argument("--output", default=None, help="output file (default: stdout)")
    _add_decimals_argument(p)
    p.set_defaults(func=_run_wqi)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns 0 on success and 2 on invalid input."""
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _tool_main(tool: str) -> int:
    return main([tool, *sys.argv[1:]])


def main_stock() -> int:
    """Entry point ``bluecarbon-stock`` (same as ``bluecarbon stock``)."""
    return _tool_main("stock")


def main_sequester() -> int:
    """Entry point ``bluecarbon-sequester`` (same as ``bluecarbon sequester``)."""
    return _tool_main("sequester")


def main_predict() -> int:
    """Entry point ``bluecarbon-predict`` (same as ``bluecarbon predict``)."""
    return _tool_main("predict")


def main_wqi() -> int:
    """Entry point ``bluecarbon-wqi`` (same as ``bluecarbon wqi``)."""
    return _tool_main("wqi")


if __name__ == "__main__":
    sys.exit(main())
