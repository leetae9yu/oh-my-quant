from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from omq.research.equity_risk_contracts import prediction_specs
from omq.research.equity_risk_metrics import (
    gaussian_tail_probability,
    monthly_metrics,
    qlike_values,
    summary_metrics,
)
from omq.research.equity_risk_portfolios import risk_sort_portfolios


def _prediction_frame() -> pl.DataFrame:
    months = [date(2000, 1, 31)] * 2 + [date(2000, 2, 29)]
    returns = [1.0, 1.0, 2.0]
    data: dict[str, list[date] | list[int] | list[float] | list[bool]] = {
        "target_month": months,
        "permno": [1, 2, 1],
        "target_return": returns,
        "target_second_moment": [1.0, 1.0, 4.0],
        "target_observed": [True, True, True],
    }
    for spec in prediction_specs():
        data[spec.column] = [1.0, 1.0, 1.0]
    return pl.DataFrame(data)


def test_summary_qlike_is_month_equal_not_stock_equal() -> None:
    # Given
    predictions = _prediction_frame()

    # When
    monthly = monthly_metrics(predictions)
    summary = summary_metrics(monthly)
    historical = summary.filter(
        pl.col("model_family") == "historical_36m"
    )

    # Then
    assert historical.get_column("month_equal_qlike").item() == pytest.approx(2.5)
    assert historical.get_column("observations").item() == 3


def test_qlike_and_gaussian_tail_follow_registered_formulas() -> None:
    # Given
    returns = np.asarray([0.2, -0.1])
    forecasts = np.asarray([0.04, 0.01])

    # When
    qlike = qlike_values(returns, forecasts)
    tail = gaussian_tail_probability(forecasts)

    # Then
    assert qlike == pytest.approx(
        np.log(forecasts) + np.square(returns) / forecasts
    )
    assert tail[0] > tail[1]
    assert np.all((tail >= 0) & (tail <= 1))


def test_risk_sort_reports_both_missing_return_sensitivities() -> None:
    # Given
    permnos = list(range(1, 11))
    returns = [None, 0.01, 0.02, 0.03, 0.04, -0.01, -0.02, -0.03, -0.04, None]
    data: dict[str, list[date] | list[int] | list[float | None] | list[bool]] = {
        "target_month": [date(2000, 1, 31)] * 10,
        "permno": permnos,
        "target_return": returns,
        "target_observed": [value is not None for value in returns],
    }
    for spec in prediction_specs():
        data[spec.column] = [float(value) for value in permnos]
    frame = pl.DataFrame(data)

    # When
    rows = risk_sort_portfolios(frame).rows.filter(
        (pl.col("model_family") == "hgb_poisson")
        & (pl.col("feature_set") == "base")
    )

    # Then
    assert set(rows.get_column("missing_scenario")) == {
        "observed_only",
        "missing_zero",
        "missing_minus_one",
    }
    zero = rows.filter(
        pl.col("missing_scenario") == "missing_zero"
    ).get_column("gross_usd_return").item()
    minus_one = rows.filter(
        pl.col("missing_scenario") == "missing_minus_one"
    ).get_column("gross_usd_return").item()
    assert zero != minus_one
