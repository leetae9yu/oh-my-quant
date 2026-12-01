from pathlib import Path

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import pytest

from omq.research.retail_market import (
    EXPECTED_PERMNOS,
    TICKERS,
    RetailMarketError,
    construct_retail_market,
    load_retail_market,
)

ROOT = Path(__file__).resolve().parents[1]


def _raw_market(*, split_bil: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    days = pd.bdate_range("2007-01-02", periods=320)
    records: list[dict[str, str | float | int | pd.Timestamp]] = []
    for asset, ticker in enumerate(TICKERS):
        angle = np.arange(len(days), dtype=float)
        returns = 0.0002 + 0.001 * (asset + 1) * np.sin(angle / (asset + 3))
        prices = 100 * np.cumprod(1 + returns)
        if ticker == "BIL" and split_bil:
            prices[160:] *= 2
            returns[160] = prices[160] / prices[159] / 2 - 1
        for day, price, retx in zip(days, prices, returns, strict=True):
            records.append({
                "permno": EXPECTED_PERMNOS[ticker],
                "date": day,
                "ticker": ticker,
                "ret": retx,
                "retx": retx,
                "prc": price,
                "div": 0.0,
            })
    daily = pd.DataFrame(records)
    distributions = pd.DataFrame(columns=["permno", "ex_date", "pay_date", "amount"])
    fx = pd.DataFrame([
        {"date": day, "tocurd": currency, "exrattpd": "AR", "exratd": value}
        for day in days
        for currency, value in (("USD", 1.0), ("KRW", 1000.0))
    ])
    return daily, distributions, fx


def test_split_is_explicit_while_economic_price_remains_continuous() -> None:
    # Given
    daily, distributions, fx = _raw_market(split_bil=True)

    # When
    market = construct_retail_market(daily, distributions, fx, EXPECTED_PERMNOS)

    # Then
    action = market.corporate_actions[0]
    bil = TICKERS.index("BIL")
    assert action.ticker == "BIL"
    assert action.price_factor == pytest.approx(2)
    assert action.share_multiplier == pytest.approx(0.5)
    assert market.actual_price_usd[159, bil] * 2 == pytest.approx(
        market.native.price[159, bil]
    )
    assert market.actual_price_usd[160, bil] == pytest.approx(
        market.native.price[160, bil]
    )
    with pytest.raises(RetailMarketError, match="corporate_action_hook_required"):
        market.require_whole_share_support()


def test_local_wrds_market_has_expected_action_and_distribution_identity() -> None:
    # Given / When
    market = load_retail_market(ROOT)

    # Then
    assert market.native.tickers == TICKERS
    assert market.native.closes[0].date().isoformat() == "2007-06-01"
    assert market.native.closes[-1].date().isoformat() == "2026-01-01"
    assert len(market.corporate_actions) == 1
    action = market.corporate_actions[0]
    assert (action.ticker, action.price_factor, action.share_multiplier) == (
        "BIL", pytest.approx(2), pytest.approx(0.5),
    )
    assert max(row.max_retx_error for row in market.audits) == pytest.approx(
        0.005533454288509549,
    )
    ief = next(row for row in market.audits if row.ticker == "IEF")
    assert ief.max_retx_error_close_kst.isoformat() == (
        "2009-11-03T06:00:00+09:00"
    )
    assert market.source_daily_rows == 39_896
    assert market.source_distribution_rows == 878
    assert sum(row.distributions for row in market.audits) > 800
