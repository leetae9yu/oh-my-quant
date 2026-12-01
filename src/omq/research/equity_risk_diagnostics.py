"""Size, industry, duplicate-share, and missing-label diagnostics."""

from __future__ import annotations

import polars as pl

from omq.research.equity_risk_contracts import (
    frozen_manifest,
    prediction_specs,
)

def _size_bucket_expression() -> pl.Expr:
    position = ((pl.col("signal_cap").rank(method="average") - 0.5) / pl.len()).over("target_month")
    return (
        pl.when(position < 1 / 3).then(pl.lit("small"))
        .when(position < 2 / 3).then(pl.lit("mid"))
        .otherwise(pl.lit("large")).alias("size_bucket")
    )


def stability_metrics(predictions: pl.DataFrame) -> pl.DataFrame:
    """Return month-equal QLIKE by size, industry, and duplicate-share status."""
    base = predictions.with_columns(
        _size_bucket_expression(),
        pl.col("fund_duplicate_share_class")
        .fill_null(False)
        .cast(pl.String)
        .alias("duplicate_bucket"),
    )
    dimensions = (
        ("size", "size_bucket"),
        ("industry", "sic2"),
        ("duplicate_share_class", "duplicate_bucket"),
    )
    parts: list[pl.DataFrame] = []
    for dimension, column in dimensions:
        for spec in prediction_specs():
            scored = (
                base.filter(
                    pl.col("target_observed")
                    & pl.col(spec.column).is_finite()
                    & (pl.col(spec.column) > 0)
                    & pl.col(column).is_not_null()
                )
                .with_columns(
                    (
                        pl.col(spec.column).log()
                        + pl.col("target_second_moment") / pl.col(spec.column)
                    ).alias("qlike")
                )
                .group_by(["target_month", column])
                .agg(
                    pl.len().alias("observations"),
                    pl.col("qlike").mean().alias("mean_qlike"),
                )
                .group_by(column)
                .agg(
                    pl.len().alias("months"),
                    pl.col("observations").sum(),
                    pl.col("mean_qlike").mean().alias("month_equal_qlike"),
                )
                .rename({column: "bucket"})
                .with_columns(
                    pl.lit(dimension).alias("dimension"),
                    pl.lit(spec.family.value).alias("model_family"),
                    pl.lit(spec.feature_set.value).alias("feature_set"),
                )
            )
            parts.append(scored)
    return pl.concat(parts, how="diagonal_relaxed").select(
        "dimension",
        "bucket",
        "model_family",
        "feature_set",
        "months",
        "observations",
        "month_equal_qlike",
    )


def missing_label_diagnostics(predictions: pl.DataFrame) -> pl.DataFrame:
    """Report missing target labels by month, size, and signal availability."""
    base = predictions.with_columns(_size_bucket_expression())
    parts = [
        _missing_group(base, "month", "target_month"),
        _missing_group(base, "size", "size_bucket"),
    ]
    groups = frozen_manifest()["feature_groups"]
    features = (
        *groups["base"],
        *groups["behavior"],
        *groups["fund"],
        *groups["liquidity"],
    )
    for feature in features:
        flagged = base.with_columns(
            pl.when(pl.col(feature).is_null())
            .then(pl.lit("missing"))
            .otherwise(pl.lit("observed"))
            .alias("signal_state")
        )
        part = _missing_group(flagged, f"signal:{feature}", "signal_state")
        parts.append(part)
    return pl.concat(parts, how="diagonal_relaxed")


def _missing_group(frame: pl.DataFrame, dimension: str, column: str) -> pl.DataFrame:
    return (
        frame.filter(pl.col(column).is_not_null())
        .with_columns(pl.col(column).cast(pl.String))
        .group_by(column)
        .agg(
            pl.len().alias("rows"),
            pl.col("target_observed").sum().alias("observed_labels"),
        )
        .rename({column: "bucket"})
        .with_columns(
            (pl.col("rows") - pl.col("observed_labels")).alias("missing_labels"),
            (
                (pl.col("rows") - pl.col("observed_labels")) / pl.col("rows")
            ).alias("missing_rate"),
            pl.lit(dimension).alias("dimension"),
        )
        .select(
            "dimension",
            "bucket",
            "rows",
            "observed_labels",
            "missing_labels",
            "missing_rate",
        )
    )
