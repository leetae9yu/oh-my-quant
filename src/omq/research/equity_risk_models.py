"""Frozen E1-E3 model fitting and train-only preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, hstack
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor

from omq.research.equity_risk_contracts import (
    MODEL_SEED,
    PREDICTION_FLOOR,
    ModelFamily,
    ModelSpec,
    model_specs,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CategoryEncoding:
    """Training-derived categorical levels for one model fit."""

    levels: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class LinearEncoding:
    """Training-only medians, numeric scaling, and categorical levels."""

    medians: FloatArray
    means: FloatArray
    scales: FloatArray
    categories: CategoryEncoding


def _numeric_matrix(frame: pl.DataFrame, columns: tuple[str, ...]) -> FloatArray:
    return np.asarray(frame.select(columns).to_numpy(), dtype=np.float64)


def _category_values(frame: pl.DataFrame, column: str) -> list[str | None]:
    return frame.get_column(column).cast(pl.String).to_list()


def fit_category_encoding(
    frame: pl.DataFrame,
    columns: tuple[str, ...],
) -> CategoryEncoding:
    """Fit sorted categorical levels from training data only."""
    levels = tuple(
        tuple(sorted(value for value in set(_category_values(frame, column)) if value))
        for column in columns
    )
    return CategoryEncoding(levels)


def hgb_matrix(
    frame: pl.DataFrame,
    spec: ModelSpec,
    encoding: CategoryEncoding,
) -> FloatArray:
    """Build an HGB matrix while preserving native numeric missingness."""
    numeric = _numeric_matrix(frame, spec.numeric_features)
    encoded: list[FloatArray] = [numeric]
    for column, levels in zip(spec.categorical_features, encoding.levels, strict=True):
        mapping = {value: float(index) for index, value in enumerate(levels)}
        values = _category_values(frame, column)
        encoded.append(
            np.asarray(
                [mapping.get(value, np.nan) if value is not None else np.nan for value in values],
                dtype=np.float64,
            ).reshape(-1, 1)
        )
    return np.hstack(encoded)


def fit_linear_encoding(frame: pl.DataFrame, spec: ModelSpec) -> LinearEncoding:
    """Fit deterministic numeric medians and category levels on training rows."""
    numeric = _numeric_matrix(frame, spec.numeric_features)
    medians = np.zeros(numeric.shape[1], dtype=np.float64)
    for index in range(numeric.shape[1]):
        observed = numeric[:, index][np.isfinite(numeric[:, index])]
        medians[index] = float(np.median(observed)) if len(observed) else 0.0
    filled = np.where(np.isfinite(numeric), numeric, medians)
    scales = filled.std(axis=0)
    return LinearEncoding(
        medians=medians,
        means=filled.mean(axis=0),
        scales=np.where(scales > 0, scales, 1.0),
        categories=fit_category_encoding(frame, spec.categorical_features),
    )


def linear_matrix(
    frame: pl.DataFrame,
    spec: ModelSpec,
    encoding: LinearEncoding,
) -> csc_matrix:
    """Apply train-only median, missing-indicator, and one-hot transforms."""
    numeric = _numeric_matrix(frame, spec.numeric_features)
    missing = ~np.isfinite(numeric)
    filled = np.where(missing, encoding.medians, numeric)
    del numeric
    filled -= encoding.means
    filled /= encoding.scales
    rows_count, numeric_count = filled.shape
    # Build dense numeric columns directly in CSC: converting via COO otherwise
    # allocates two full row/column coordinate arrays before another CSR copy.
    columns = [
        csc_matrix((
            filled.ravel(order="F"),
            np.tile(np.arange(rows_count, dtype=np.int32), numeric_count),
            np.arange(numeric_count + 1, dtype=np.int32) * rows_count,
        ), shape=filled.shape),
        csc_matrix(missing),
    ]
    del filled, missing
    for column, levels in zip(
        spec.categorical_features,
        encoding.categories.levels,
        strict=True,
    ):
        values = _category_values(frame, column)
        mapping = {value: index for index, value in enumerate(levels)}
        indices = np.asarray([
            mapping.get(value, -1) if value is not None else len(levels)
            for value in values
        ], dtype=np.int32)
        rows = np.flatnonzero(indices >= 0)
        columns.append(
            csc_matrix(
                (np.ones(len(rows)), (rows, indices[rows])),
                shape=(len(values), len(levels) + 1),
            )
        )
    return csc_matrix(hstack(columns, format="csc"))


def _target(frame: pl.DataFrame) -> FloatArray:
    return np.asarray(
        frame.get_column("target_second_moment").to_numpy(),
        dtype=np.float64,
    )


def fit_predict_hgb(
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    spec: ModelSpec,
) -> FloatArray:
    """Fit and predict the frozen nonlinear Poisson second-moment model."""
    encoding = fit_category_encoding(train, spec.categorical_features)
    x_train = hgb_matrix(train, spec, encoding)
    x_evaluation = hgb_matrix(evaluation, spec, encoding)
    model = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=60,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=MODEL_SEED,
    )
    _ = model.set_params(
        categorical_features=(
            [False] * len(spec.numeric_features)
            + [True] * len(spec.categorical_features)
        ),
        early_stopping=False,
    )
    _ = model.fit(x_train, _target(train))
    return np.maximum(
        np.asarray(model.predict(x_evaluation), dtype=np.float64),
        PREDICTION_FLOOR,
    )


def fit_predict_linear(
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
    spec: ModelSpec,
) -> FloatArray:
    """Fit and predict the alpha-one linear Poisson comparison."""
    encoding = fit_linear_encoding(train, spec)
    model = PoissonRegressor(alpha=1.0, max_iter=1000, tol=1e-8)
    _ = model.fit(linear_matrix(train, spec, encoding), _target(train))
    return np.maximum(
        np.asarray(
            model.predict(linear_matrix(evaluation, spec, encoding)),
            dtype=np.float64,
        ),
        PREDICTION_FLOOR,
    )


def historical_prediction(frame: pl.DataFrame) -> FloatArray:
    """Return the unfitted 36-month historical second moment comparison."""
    values = np.asarray(
        frame.get_column("base_second_moment_36m").to_numpy(),
        dtype=np.float64,
    )
    return np.where(
        np.isfinite(values),
        np.maximum(values, PREDICTION_FLOOR),
        np.nan,
    )


def fit_annual_predictions(
    train: pl.DataFrame,
    evaluation: pl.DataFrame,
) -> pl.DataFrame:
    """Fit every frozen model and append wide predictions to evaluation rows."""
    predictions: list[pl.Series] = []
    for spec in model_specs():
        match spec.family:
            case ModelFamily.HGB:
                values = fit_predict_hgb(train, evaluation, spec)
            case ModelFamily.LINEAR:
                values = fit_predict_linear(train, evaluation, spec)
            case ModelFamily.HISTORICAL:
                raise AssertionError("historical comparison is not a fitted ModelSpec")
            case unreachable:
                assert_never(unreachable)
        predictions.append(pl.Series(spec.prediction_column, values))
    predictions.append(
        pl.Series("pred_historical_36m", historical_prediction(evaluation))
    )
    return evaluation.with_columns(predictions)
