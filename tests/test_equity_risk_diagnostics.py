from datetime import date

import numpy as np
import polars as pl
import pytest

from omq.research.equity_risk_contracts import prediction_specs
from omq.research.equity_risk_diagnostics import _size_bucket_expression
from omq.research.equity_risk_portfolios import risk_sort_portfolios


def test_size_buckets_do_not_change_when_another_month_is_appended() -> None:
    # Given: the second month has three times as many securities.
    first = pl.DataFrame({"target_month": [date(2000, 1, 31)] * 3, "signal_cap": [1., 2., 3.]})
    second = pl.DataFrame({"target_month": [date(2000, 2, 29)] * 9, "signal_cap": list(np.arange(1., 10.))})
    # When
    alone = first.with_columns(_size_bucket_expression())["size_bucket"].to_list()
    together = pl.concat([first, second]).with_columns(_size_bucket_expression())["size_bucket"].to_list()[:3]
    # Then
    assert alone == together == ["small", "mid", "large"]


def test_equal_capitalizations_share_a_size_bucket() -> None:
    # Given / When
    frame = pl.DataFrame({"target_month": [date(2000, 1, 31)] * 6, "signal_cap": [5.] * 6})
    buckets = frame.with_columns(_size_bucket_expression())["size_bucket"].to_list()
    # Then: average-rank ties belong together, not arbitrary input-order terciles.
    assert buckets == ["mid"] * 6


def test_spread_cost_charges_both_legs_in_one_way_notional_units() -> None:
    # Given: formation then complete replacement of both legs, with zero returns.
    frame = pl.DataFrame({
        "target_month": [date(2000, 1, 31)] * 10 + [date(2000, 2, 29)] * 10,
        "permno": list(range(20)), "target_return": [0.] * 20,
    })
    frame = frame.with_columns([
        pl.Series(spec.column, list(np.arange(10.)) * 2) for spec in prediction_specs()
    ])
    # When
    output = risk_sort_portfolios(frame).rows.filter(
        (pl.col("model_family") == "hgb_poisson") & (pl.col("feature_set") == "base")
        & (pl.col("missing_scenario") == "missing_zero")
    ).sort("target_month")
    # Then: opening trades two units; replacing both legs trades four units.
    assert output["spread_after_transaction_cost_proxy"].to_list() == pytest.approx([-0.002, -0.004])
    assert output["traded_notional"].to_list() == pytest.approx([2, 4])


def test_unchanged_names_still_require_trades_after_relative_price_drift() -> None:
    # Given: one of two equally weighted low-risk stocks doubles.
    frame = pl.DataFrame({
        "target_month": [date(2000, 1, 31)] * 10 + [date(2000, 2, 29)] * 10,
        "permno": list(range(10)) * 2, "target_return": [1.] + [0.] * 19,
    }).with_columns([
        pl.Series(spec.column, list(np.arange(10.)) * 2) for spec in prediction_specs()
    ])
    # When
    output = risk_sort_portfolios(frame).rows.filter(
        (pl.col("model_family") == "hgb_poisson") & (pl.col("feature_set") == "base")
        & (pl.col("missing_scenario") == "missing_zero")
    ).sort("target_month")
    # Then: restoring 2/3,1/3 to 1/2,1/2 trades 1/3 of a unit.
    assert output["traded_notional"][1] == pytest.approx(1 / 3)
    assert output["spread_after_transaction_cost_proxy"][1] == pytest.approx(-0.001 / 3)
