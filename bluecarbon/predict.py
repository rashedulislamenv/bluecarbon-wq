"""Data-driven predictor of soil carbon density from site covariates.

A random forest or gradient boosting regressor is wrapped in a scikit-learn
``Pipeline`` whose first step one-hot encodes categorical covariates (for
example vegetation type) and passes numeric covariates (for example
salinity, elevation relative to mean sea level, distance to channel, mud
fraction) through unchanged.

Model skill is estimated with grouped K-fold cross-validation: all sampling
points of a site are kept in the same fold, so a model is always scored on
sites it has not seen.  Random K-fold would let points from the same site
appear in both training and test data and overstate skill.

Metrics (``y`` observed, ``p`` predicted, ``n`` test points)::

    R2   = 1 - sum((y - p)^2) / sum((y - mean(y))^2)
    RMSE = sqrt(sum((y - p)^2) / n)          [target units]
    MAE  = sum(|y - p|) / n                  [target units]

Permutation importance of a covariate is the decrease in held-out R2 when
that covariate column is randomly shuffled, averaged over repeats and
folds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODELS: tuple[str, ...] = ("rf", "gb")
_BUNDLE_KEYS = frozenset(
    {
        "pipeline",
        "model",
        "target",
        "features",
        "numeric_features",
        "categorical_features",
        "n_training_rows",
        "sklearn_version",
    }
)


def split_feature_types(df: pd.DataFrame, features: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split feature columns into (numeric, categorical) by dtype.

    Boolean and non-numeric columns are treated as categorical.
    """
    numeric: list[str] = []
    categorical: list[str] = []
    for col in features:
        dtype = df[col].dtype
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def build_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    model: str = "rf",
    n_estimators: int = 300,
    random_state: int = 0,
) -> Pipeline:
    """Return an unfitted preprocessing + regressor pipeline.

    ``model`` is ``"rf"`` (``RandomForestRegressor``) or ``"gb"``
    (``GradientBoostingRegressor``); other hyper-parameters keep the
    scikit-learn defaults.  Categories unseen during training are encoded as
    all-zero indicator columns.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got '{model}'.")
    if isinstance(n_estimators, bool) or int(n_estimators) != n_estimators or n_estimators < 1:
        raise ValueError("n_estimators must be an integer >= 1.")
    if not numeric_features and not categorical_features:
        raise ValueError("At least one feature is required.")
    preprocess = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(categorical_features)),
            ("numeric", "passthrough", list(numeric_features)),
        ]
    )
    if model == "rf":
        regressor: Any = RandomForestRegressor(
            n_estimators=int(n_estimators), random_state=random_state
        )
    else:
        regressor = GradientBoostingRegressor(
            n_estimators=int(n_estimators), random_state=random_state
        )
    return Pipeline([("preprocess", preprocess), ("regressor", regressor)])


def select_features(
    df: pd.DataFrame,
    target: str,
    features: Sequence[str] | None = None,
    exclude: Sequence[str] = (),
) -> list[str]:
    """Return the feature columns to use.

    With ``features=None`` every column except ``target`` and those in
    ``exclude`` (for example the group column and row identifiers) is used.
    """
    if features is None:
        chosen = [c for c in df.columns if c != target and c not in set(exclude)]
    else:
        chosen = list(features)
        missing = [c for c in chosen if c not in df.columns]
        if missing:
            raise ValueError(f"Feature column(s) not found in the data: {missing}")
        if target in chosen:
            raise ValueError("The target column cannot also be a feature.")
        if len(set(chosen)) != len(chosen):
            raise ValueError("Feature names must be unique.")
    if not chosen:
        raise ValueError("No feature columns selected.")
    return chosen


def _feature_frame(
    df: pd.DataFrame, numeric: Sequence[str], categorical: Sequence[str]
) -> pd.DataFrame:
    """Validate and return the feature matrix in training column order."""
    columns = [*numeric, *categorical]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing feature column(s): {missing}")
    frame = df[columns].copy()
    with_nan = [c for c in columns if frame[c].isna().any()]
    if with_nan:
        raise ValueError(
            f"Feature column(s) {with_nan} contain missing values; remove or impute them first."
        )
    for col in numeric:
        if not pd.api.types.is_numeric_dtype(frame[col].dtype):
            raise ValueError(f"Feature '{col}' was numeric in training but is not numeric here.")
        frame[col] = frame[col].astype(float)
    for col in categorical:
        frame[col] = frame[col].astype(str).astype(object)
    return frame


def _target_vector(df: pd.DataFrame, target: str) -> np.ndarray:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in the data.")
    if not pd.api.types.is_numeric_dtype(df[target].dtype):
        raise ValueError(f"Target column '{target}' must be numeric.")
    y = df[target].to_numpy(dtype=float)
    if np.any(~np.isfinite(y)):
        raise ValueError(f"Target column '{target}' contains missing or non-finite values.")
    return y


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return R2, RMSE and MAE (RMSE and MAE in the units of the target)."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


@dataclass(frozen=True)
class CVResult:
    """Result of :func:`cross_validate_grouped`.

    Attributes
    ----------
    folds:
        One row per fold: ``fold``, ``n_train``, ``n_test``,
        ``n_test_groups``, ``r2``, ``rmse``, ``mae``.
    summary:
        Mean and standard deviation of each metric across folds, the pooled
        out-of-fold metrics, and the run settings.
    importance:
        Permutation importance per feature (decrease in held-out R2):
        ``feature``, ``importance_mean`` (mean over folds),
        ``importance_sd`` (standard deviation across folds), sorted
        descending.
    out_of_fold:
        Out-of-fold prediction for every row, aligned with the input index.
    """

    folds: pd.DataFrame
    summary: dict[str, Any]
    importance: pd.DataFrame
    out_of_fold: pd.Series


def cross_validate_grouped(
    df: pd.DataFrame,
    target: str,
    group: str,
    features: Sequence[str] | None = None,
    exclude: Sequence[str] = (),
    model: str = "rf",
    n_splits: int = 5,
    n_estimators: int = 300,
    n_repeats: int = 10,
    random_state: int = 0,
) -> CVResult:
    """Grouped K-fold cross-validation with permutation importance.

    Parameters
    ----------
    df:
        Table with the target, the group column and the covariates.
    target:
        Name of the numeric column to predict (e.g. carbon density in
        g C cm-3).
    group:
        Column identifying the site; rows sharing a value never straddle
        training and test data.  It is not used as a feature unless listed
        explicitly in ``features``.
    features, exclude:
        See :func:`select_features`.
    model, n_estimators, random_state:
        See :func:`build_pipeline`.
    n_splits:
        Number of folds (2 <= n_splits <= number of groups).
    n_repeats:
        Shuffles per feature and fold for permutation importance.
    """
    if group not in df.columns:
        raise ValueError(f"Group column '{group}' not found in the data.")
    if df[group].isna().any():
        raise ValueError(f"Group column '{group}' contains missing values.")
    if isinstance(n_repeats, bool) or int(n_repeats) != n_repeats or n_repeats < 1:
        raise ValueError("n_repeats must be an integer >= 1.")
    y = _target_vector(df, target)
    chosen = select_features(df, target, features, exclude=[*exclude, group])
    numeric, categorical = split_feature_types(df, chosen)
    X = _feature_frame(df, numeric, categorical)
    groups = df[group].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    if isinstance(n_splits, bool) or int(n_splits) != n_splits or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2.")
    if n_splits > n_groups:
        raise ValueError(
            f"n_splits={n_splits} exceeds the number of groups ({n_groups}) in '{group}'."
        )

    out_of_fold = np.full(len(df), np.nan)
    fold_rows: list[dict[str, Any]] = []
    fold_importances: list[np.ndarray] = []
    splitter = GroupKFold(n_splits=int(n_splits))
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups), start=1):
        pipeline = build_pipeline(numeric, categorical, model, n_estimators, random_state)
        pipeline.fit(X.iloc[train_idx], y[train_idx])
        predicted = pipeline.predict(X.iloc[test_idx])
        out_of_fold[test_idx] = predicted
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_test_groups": int(len(np.unique(groups[test_idx]))),
                **regression_metrics(y[test_idx], predicted),
            }
        )
        importance = permutation_importance(
            pipeline,
            X.iloc[test_idx],
            y[test_idx],
            scoring="r2",
            n_repeats=int(n_repeats),
            random_state=random_state,
        )
        fold_importances.append(importance.importances_mean)

    folds = pd.DataFrame(fold_rows)
    stacked = np.vstack(fold_importances)
    importance_table = (
        pd.DataFrame(
            {
                "feature": list(X.columns),
                "importance_mean": stacked.mean(axis=0),
                "importance_sd": stacked.std(axis=0, ddof=1),
            }
        )
        .sort_values("importance_mean", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    summary: dict[str, Any] = {
        "model": model,
        "target": target,
        "group": group,
        "features": list(X.columns),
        "n_rows": int(len(df)),
        "n_groups": int(n_groups),
        "n_splits": int(n_splits),
        "n_estimators": int(n_estimators),
        "random_state": random_state,
    }
    for metric in ("r2", "rmse", "mae"):
        summary[f"{metric}_fold_mean"] = float(folds[metric].mean())
        summary[f"{metric}_fold_sd"] = float(folds[metric].std(ddof=1))
    for metric, value in regression_metrics(y, out_of_fold).items():
        summary[f"{metric}_pooled"] = value
    return CVResult(
        folds=folds,
        summary=summary,
        importance=importance_table,
        out_of_fold=pd.Series(out_of_fold, index=df.index, name=f"oof_{target}"),
    )


def train(
    df: pd.DataFrame,
    target: str,
    features: Sequence[str] | None = None,
    exclude: Sequence[str] = (),
    model: str = "rf",
    n_estimators: int = 300,
    random_state: int = 0,
) -> dict[str, Any]:
    """Fit the pipeline on all rows and return a model bundle.

    The bundle is a dictionary holding the fitted ``pipeline`` together with
    the ``target`` name, the feature lists, the model type, the number of
    training rows and the scikit-learn version used.
    """
    y = _target_vector(df, target)
    chosen = select_features(df, target, features, exclude)
    numeric, categorical = split_feature_types(df, chosen)
    X = _feature_frame(df, numeric, categorical)
    pipeline = build_pipeline(numeric, categorical, model, n_estimators, random_state)
    pipeline.fit(X, y)
    return {
        "pipeline": pipeline,
        "model": model,
        "target": target,
        "features": list(X.columns),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "n_training_rows": int(len(df)),
        "sklearn_version": sklearn.__version__,
    }


def predict(bundle: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Predict the target for new rows with a bundle from :func:`train`.

    ``df`` must contain every feature column used in training; extra columns
    are ignored.  Predictions are in the units of the training target.
    """
    _check_bundle(bundle)
    X = _feature_frame(df, bundle["numeric_features"], bundle["categorical_features"])
    return np.asarray(bundle["pipeline"].predict(X), dtype=float)


def save_model(bundle: dict[str, Any], path: str | Path) -> None:
    """Save a model bundle with joblib."""
    _check_bundle(bundle)
    joblib.dump(bundle, Path(path))


def load_model(path: str | Path) -> dict[str, Any]:
    """Load a model bundle saved by :func:`save_model`.

    joblib files are pickles: only load files you created or trust, and use
    the same scikit-learn version that wrote the file (stored in the bundle
    as ``sklearn_version``).
    """
    bundle = joblib.load(Path(path))
    _check_bundle(bundle)
    return bundle


def _check_bundle(bundle: Any) -> None:
    if not isinstance(bundle, dict) or not _BUNDLE_KEYS.issubset(bundle):
        raise ValueError("Not a bluecarbon model bundle (expected the output of train()).")
