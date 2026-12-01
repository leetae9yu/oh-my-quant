"""Month-equal E1-E3 scores, rank IC, and Gaussian tail diagnostics."""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtr
from scipy.stats import rankdata

from omq.research.equity_risk_contracts import (
    PREDICTION_FLOOR,
    TAIL_THRESHOLD,
    prediction_specs,
)

FloatArray = NDArray[np.float64]


def qlike_values(
    realized_return: FloatArray,
    predicted_second_moment: FloatArray,
) -> FloatArray:
    """Return log(v) + R squared / v for positive second-moment forecasts."""
    variance = np.maximum(predicted_second_moment, PREDICTION_FLOOR)
    return np.log(variance) + np.square(realized_return) / variance


def gaussian_tail_probability(predicted_second_moment: FloatArray) -> FloatArray:
    """Return the secondary zero-mean Gaussian P(R <= -10%) approximation."""
    variance = np.maximum(predicted_second_moment, PREDICTION_FLOOR)
    return np.asarray(ndtr(TAIL_THRESHOLD / np.sqrt(variance)), dtype=np.float64)


def rank_ic(
    predicted_second_moment: FloatArray,
    realized_second_moment: FloatArray,
) -> float:
    """Return Spearman rank correlation, or NaN when ranks are constant."""
    if len(predicted_second_moment) < 2:
        return np.nan
    predicted_rank = np.asarray(rankdata(predicted_second_moment), dtype=np.float64)
    realized_rank = np.asarray(rankdata(realized_second_moment), dtype=np.float64)
    if np.ptp(predicted_rank) == 0 or np.ptp(realized_rank) == 0:
        return np.nan
    return float(np.corrcoef(predicted_rank, realized_rank)[0, 1])


def monthly_metrics(predictions: pl.DataFrame) -> pl.DataFrame:
    """Score each model by target month so months receive equal aggregate weight."""
    rows: list[dict[str, str | int | float]] = []
    observed = predictions.filter(pl.col("target_observed"))
    for month_frame in observed.partition_by("target_month", maintain_order=True):
        month = month_frame.get_column("target_month").item(0)
        returns = np.asarray(
            month_frame.get_column("target_return").to_numpy(),
            dtype=np.float64,
        )
        realized_second = np.square(returns)
        tail_event = returns <= TAIL_THRESHOLD
        for spec in prediction_specs():
            forecast = np.asarray(
                month_frame.get_column(spec.column).to_numpy(),
                dtype=np.float64,
            )
            valid = np.isfinite(returns) & np.isfinite(forecast) & (forecast > 0)
            count = int(valid.sum())
            if count == 0:
                continue
            scored_returns = returns[valid]
            scored_forecast = forecast[valid]
            probabilities = gaussian_tail_probability(scored_forecast)
            scored_tail = tail_event[valid].astype(np.float64)
            rows.append({
                "target_month": str(month),
                "model_family": spec.family.value,
                "feature_set": spec.feature_set.value,
                "observations": count,
                "mean_qlike": float(
                    np.mean(qlike_values(scored_returns, scored_forecast))
                ),
                "rank_ic": rank_ic(scored_forecast, realized_second[valid]),
                "tail_brier": float(np.mean(np.square(probabilities - scored_tail))),
                "tail_mean_probability": float(np.mean(probabilities)),
                "tail_event_rate": float(np.mean(scored_tail)),
            })
    return pl.DataFrame(rows)


def summary_metrics(monthly: pl.DataFrame) -> pl.DataFrame:
    """Aggregate monthly scores without stock-count weighting."""
    summary = (
        monthly.group_by(["model_family", "feature_set"])
        .agg(
            pl.len().alias("months"),
            pl.col("observations").sum().alias("observations"),
            pl.col("mean_qlike").mean().alias("month_equal_qlike"),
            pl.col("rank_ic").mean().alias("mean_rank_ic"),
            pl.col("tail_brier").mean().alias("month_equal_tail_brier"),
            pl.col("tail_mean_probability").mean(),
            pl.col("tail_event_rate").mean(),
        )
        .sort(["model_family", "feature_set"])
    )
    baselines = summary.filter(pl.col("feature_set") == "base").select(
        "model_family",
        pl.col("month_equal_qlike").alias("baseline_qlike"),
    )
    return (
        summary.join(baselines, on="model_family", how="left")
        .with_columns(
            (
                pl.col("baseline_qlike") - pl.col("month_equal_qlike")
            ).alias("qlike_improvement_vs_base")
        )
        .drop("baseline_qlike")
    )


def calibration_bins(predictions: pl.DataFrame) -> pl.DataFrame:
    """Aggregate Gaussian tail probabilities into model-specific deciles."""
    rows: list[pl.DataFrame] = []
    observed = predictions.filter(pl.col("target_observed"))
    for spec in prediction_specs():
        frame = (
            observed.select(
                pl.col("target_return"),
                pl.col(spec.column).alias("forecast"),
            )
            .filter(pl.col("forecast").is_finite() & (pl.col("forecast") > 0))
            .with_columns(
                pl.Series(
                    "tail_probability",
                    gaussian_tail_probability(
                        np.asarray(
                            observed.filter(
                                pl.col(spec.column).is_finite()
                                & (pl.col(spec.column) > 0)
                            )
                            .get_column(spec.column)
                            .to_numpy(),
                            dtype=np.float64,
                        )
                    ),
                )
            )
            .with_columns(
                pl.col("tail_probability")
                .qcut(10, labels=None, allow_duplicates=True)
                .alias("probability_bin"),
                (pl.col("target_return") <= TAIL_THRESHOLD).alias("tail_event"),
            )
            .group_by("probability_bin")
            .agg(
                pl.len().alias("observations"),
                pl.col("tail_probability").mean(),
                pl.col("tail_event").mean().alias("observed_tail_rate"),
            )
            .with_columns(
                pl.lit(spec.family.value).alias("model_family"),
                pl.lit(spec.feature_set.value).alias("feature_set"),
            )
        )
        rows.append(frame)
    if not rows:
        return pl.DataFrame()
    return pl.concat(rows, how="diagonal_relaxed").sort(
        ["model_family", "feature_set", "probability_bin"]
    )
