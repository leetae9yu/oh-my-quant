from dataclasses import replace

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import pytest

from omq.research.retail_market import EXPECTED_PERMNOS, construct_retail_market
from omq.strategies.retail_allocations import (
    EXPANDED_RISKY,
    decision_dates,
    prepare_schedule,
)

TICKERS = tuple(EXPECTED_PERMNOS)


def _raw_market() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    days = pd.bdate_range("2007-01-02", periods=320)
    records: list[dict[str, str | float | int | pd.Timestamp]] = []
    for asset, ticker in enumerate(TICKERS):
        angle = np.arange(len(days), dtype=float)
        amplitude = 0.0001 if ticker == "BIL" else 0.001 * (asset + 1)
        returns = 0.0002 + amplitude * np.sin(angle / (asset + 3))
        prices = 100 * np.cumprod(1 + returns)
        for day, price, retx in zip(days, prices, returns, strict=True):
            records.append({
                "permno": EXPECTED_PERMNOS[ticker], "date": day, "ticker": ticker,
                "ret": retx, "retx": retx, "prc": price, "div": 0.0,
            })
    distributions = pd.DataFrame(
        columns=["permno", "ex_date", "pay_date", "amount"],
    )
    fx = pd.DataFrame([
        {"date": day, "tocurd": currency, "exrattpd": "AR", "exratd": value}
        for day in days
        for currency, value in (("USD", 1.0), ("KRW", 1000.0))
    ])
    return pd.DataFrame(records), distributions, fx


def test_weekly_schedule_uses_prior_252_closes_and_respects_risk_cap() -> None:
    # Given
    daily, distributions, fx = _raw_market()
    market = construct_retail_market(daily, distributions, fx, EXPECTED_PERMNOS)

    # When
    schedule = prepare_schedule(
        market,
        "F2_EXPANDED_WEEKLY",
        EXPANDED_RISKY,
        "weekly",
        first_month="2008-02",
        last_month="2008-02",
    )

    # Then
    assert schedule.decision_dates == decision_dates(
        "weekly", "2008-02", "2008-02",
    )
    assert len(schedule.decision_dates) == 4
    for audit in schedule.audits:
        assert audit.observations == 252
        assert audit.window_start_at_kst < audit.prior_close_at_kst < audit.decision_at_kst
        assert audit.forecast_risk_daily <= audit.risk_cap_daily + 1e-12
        assert sum(audit.weights.values()) == pytest.approx(1)
        assert all(weight >= 0 for weight in audit.weights.values())


def test_future_returns_cannot_change_an_already_prepared_target() -> None:
    # Given
    daily, distributions, fx = _raw_market()
    market = construct_retail_market(daily, distributions, fx, EXPECTED_PERMNOS)
    dates = decision_dates("weekly", "2008-02", "2008-02")
    first_prior = int(market.native.closes.searchsorted(dates[0], side="right")) - 1
    changed_returns = market.total_returns.copy()
    changed_returns[first_prior + 1:] *= -20
    altered = replace(market, total_returns=changed_returns)

    # When
    original = prepare_schedule(
        market, "F2_EXPANDED_WEEKLY", EXPANDED_RISKY, "weekly",
        first_month="2008-02", last_month="2008-02",
    )
    changed = prepare_schedule(
        altered, "F2_EXPANDED_WEEKLY", EXPANDED_RISKY, "weekly",
        first_month="2008-02", last_month="2008-02",
    )

    # Then
    np.testing.assert_array_equal(
        list(original.targets[dates[0]].values()),
        list(changed.targets[dates[0]].values()),
    )
    assert original.targets[dates[-1]] != changed.targets[dates[-1]]
