from __future__ import annotations

from calendar import monthrange
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest

from omq.data.risk_equity_panel import configure_duckdb
from omq.data.risk_equity_panel import feature_manifest
from omq.research.equity_risk_artifacts import ArtifactPaths
from omq.research.equity_risk_contracts import (
    AnnualWindow,
    FeatureSet,
    ModelFamily,
    ModelSpec,
    feature_columns,
)
from omq.research.equity_risk_data import load_annual_data
from omq.research.equity_risk_models import (
    fit_category_encoding,
    fit_linear_encoding,
    hgb_matrix,
    linear_matrix,
)
from omq.research.equity_risk_runner import RunConfig, run_program


def _next_month(month: date) -> date:
    year = month.year + int(month.month == 12)
    number = 1 if month.month == 12 else month.month + 1
    return date(year, number, monthrange(year, number)[1])


def _signal_months() -> tuple[date, ...]:
    months: list[date] = []
    year, number = 1994, 12
    while (year, number) <= (2000, 12):
        months.append(date(year, number, monthrange(year, number)[1]))
        year, number = (
            (year + 1, 1) if number == 12 else (year, number + 1)
        )
    return tuple(months)


def write_source_shaped_panel(panel_dir: Path) -> None:
    manifest = feature_manifest()
    groups = manifest["feature_groups"]
    numeric_features = (
        *groups["base"],
        *groups["behavior"],
        *groups["fund"],
        *groups["liquidity"],
    )
    rows: list[dict[str, str | int | float | bool | date | None]] = []
    for signal_month in _signal_months():
        target_month = _next_month(signal_month)
        for permno in range(1, 13):
            missing_target = target_month.year == 2000 and permno == 12
            target_return = (
                None
                if missing_target
                else ((permno % 7) - 3) * 0.01
                + (target_month.month - 6) * 0.0005
            )
            row: dict[str, str | int | float | bool | date | None] = {
                "permno": permno,
                "signal_month": signal_month,
                "signal_date": signal_month.replace(day=signal_month.day - 2),
                "target_month": target_month,
                "signal_cap": float(100 + permno * 10),
                "sic2": f"{20 + permno % 4:02d}",
                "exchange": ("N", "A", "Q")[permno % 3],
                "gvkey": f"G{(permno + 1) // 2:04d}",
                "target_return": target_return,
                "target_second_moment": (
                    None if target_return is None else target_return**2
                ),
                "target_observed": target_return is not None,
                "target_return_flag": "MP" if missing_target else "CR",
                "target_delist_flag": None,
                "fund_duplicate_share_class": permno in {1, 2},
            }
            for index, feature in enumerate(numeric_features):
                row[feature] = (
                    None
                    if feature == "fund_cash" and permno == 3
                    else 0.01 * (index + 1) + 0.001 * permno
                )
            rows.append(row)
    frame = pl.DataFrame(rows).with_columns(
        pl.col("signal_month").dt.year().alias("signal_year")
    )
    panel_dir.mkdir(parents=True, exist_ok=True)
    for year_frame in frame.partition_by("signal_year", maintain_order=True):
        year = int(year_frame.get_column("signal_year").item(0))
        year_frame.drop("signal_year").write_parquet(panel_dir / f"{year}.parquet")


def test_annual_split_uses_only_strictly_matured_target_months(
    tmp_path: Path,
) -> None:
    # Given
    panel_dir = tmp_path / "panel"
    write_source_shaped_panel(panel_dir)
    connection = duckdb.connect()
    configure_duckdb(connection, tmp_path / "duckdb")

    # When
    annual = load_annual_data(
        connection,
        panel_dir,
        AnnualWindow.for_year(2000),
    )

    # Then
    assert annual.audit.train_start == date(1990, 1, 1)
    assert annual.audit.train_max_target_month == date(1999, 12, 31)
    assert annual.audit.training_years == 5
    assert annual.train.get_column("target_observed").all()
    assert annual.evaluation.get_column("target_month").min() == date(2000, 1, 31)
    assert annual.evaluation.get_column("target_month").max() == date(2000, 12, 31)
    assert annual.evaluation.get_column("signal_date").min() == date(1999, 12, 29)
    assert "signal_date_1" not in annual.evaluation.columns
    assert annual.evaluation.filter(~pl.col("target_observed")).height == 12


def test_preprocessors_fit_missingness_and_categories_on_training_only() -> None:
    # Given
    spec = ModelSpec(
        ModelFamily.LINEAR,
        FeatureSet.BASE,
        ("x",),
        ("sic2", "exchange"),
    )
    train = pl.DataFrame({
        "x": [1.0, None, 3.0],
        "sic2": ["10", "20", None],
        "exchange": ["N", "Q", "N"],
    })
    evaluation = pl.DataFrame({
        "x": [None],
        "sic2": ["99"],
        "exchange": [None],
    })

    # When
    linear_encoding = fit_linear_encoding(train, spec)
    transformed = linear_matrix(evaluation, spec, linear_encoding)
    hgb_encoding = fit_category_encoding(train, spec.categorical_features)
    hgb = hgb_matrix(evaluation, spec, hgb_encoding)

    # Then
    assert linear_encoding.medians[0] == pytest.approx(2.0)
    assert transformed[0, 0] == pytest.approx(0.0)
    assert transformed[0, 1] == 1.0
    assert transformed.shape == (1, 8)
    assert np.isnan(hgb[0, 0])
    assert np.isnan(hgb[0, 1])
    assert np.isnan(hgb[0, 2])


def test_linear_numeric_encoding_is_invariant_to_feature_units() -> None:
    # Given: dollars and thousands of dollars encode the same information.
    spec = ModelSpec(ModelFamily.LINEAR, FeatureSet.BASE, ("x",), ())
    original = pl.DataFrame({"x": [1.0, None, 3.0, 5.0]})
    rescaled = original.with_columns((pl.col("x") * 1000).alias("x"))
    # When
    a = linear_matrix(original, spec, fit_linear_encoding(original, spec))
    b = linear_matrix(rescaled, spec, fit_linear_encoding(rescaled, spec))
    # Then
    np.testing.assert_allclose(a.toarray(), b.toarray())


def test_linear_categorical_encoding_has_linear_not_dense_storage() -> None:
    # Given: a wide industry vocabulary should not allocate rows times categories.
    spec = ModelSpec(ModelFamily.LINEAR, FeatureSet.BASE, ("x",), ("sic2",))
    frame = pl.DataFrame({"x": np.arange(1000, dtype=float), "sic2": [str(i % 100) for i in range(1000)]})
    # When
    matrix = linear_matrix(frame, spec, fit_linear_encoding(frame, spec))
    # Then: one numeric and one active category per row, with no dense one-hot block.
    assert matrix.shape == (1000, 103)
    assert matrix.nnz == 2000
    assert matrix.data.nbytes < 1000 * 100 * 8 / 20


def test_runner_fits_then_resumes_exact_annual_fingerprint(
    tmp_path: Path,
) -> None:
    # Given
    root = tmp_path / "repo"
    panel_dir = root / "panel"
    write_source_shaped_panel(panel_dir)
    real_root = Path(__file__).resolve().parents[1]
    config = RunConfig(
        root=real_root,
        panel_dir=panel_dir,
        artifacts=ArtifactPaths(root / "local", root / "public"),
        first_year=2000,
        last_year=2000,
    )

    # When
    first = run_program(config)
    second = run_program(config)

    # Then
    assert first[0].status == "complete"
    assert second[0].status == "skipped"
    predictions = pl.read_parquet(config.artifacts.prediction(2000))
    assert predictions.get_column("signal_date").min() == date(1999, 12, 29)
    assert "pred_hgb_poisson_behavior" in predictions.columns
    assert "pred_linear_poisson_fund" in predictions.columns
    assert "pred_historical_36m" in predictions.columns
    assert (
        config.artifacts.public_root / "equity_risk_model_summary.csv"
    ).is_file()
    assert feature_columns(FeatureSet.BEHAVIOR) != feature_columns(FeatureSet.FUND)
