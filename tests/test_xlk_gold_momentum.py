import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioPlan, make_market, run_portfolio_dca
from omq.strategies.xlk_gold_momentum import monthly_xlk_gold_momentum


def _fixture() -> tuple[pd.DataFrame, int]:
    closes = kst_closes(pd.bdate_range("2024-05-01", "2025-03-31"))
    returns = pd.DataFrame(0.0, index=closes, columns=["XLK", "GLD", "BIL"])
    funding = pd.Timestamp("2025-02-03 09:00", tz="Asia/Seoul")
    buy = int(closes.searchsorted(funding, side="right"))
    return returns, buy


def _select(returns: pd.DataFrame) -> dict[str, float]:
    market = make_market(
        returns, returns, pd.Series(1000.0, index=returns.index), {},
    )
    return monthly_xlk_gold_momentum(market, "2025-02-01", "2025-02-01")["2025-02"]


def test_signal_excludes_previous_buy_and_future_us_closes() -> None:
    # Given: gold leads at the last allowed completed close.
    returns, buy = _fixture()
    returns.iloc[buy - 2, 1] = 0.1
    changed = returns.copy()
    changed.iloc[buy - 1, 0] = 5.0
    changed.iloc[buy, 0] = 5.0
    changed.iloc[buy + 1, 0] = 5.0

    # When: the previous US close, buy close and future close are revised.
    baseline, revised = _select(returns), _select(changed)

    # Then: the funding decision cannot observe any of them.
    assert baseline == revised == {"GLD": 0.9, "BIL": 0.1}


def test_signal_uses_exactly_126_sessions_and_gold_wins_ties() -> None:
    # Given: the session just before the window favors gold, but its first
    # and last included sessions favor XLK.
    returns, buy = _fixture()
    returns.iloc[buy - 128, 1] = 4.0
    returns.iloc[buy - 127, 0] = 0.1
    returns.iloc[buy - 2, 0] = 0.1

    # When: the preceding 127th session is changed.
    selected = _select(returns)
    changed = returns.copy()
    changed.iloc[buy - 128, 1] = 100.0

    # Then: exactly buy-127 through buy-2 affect the 126-session product.
    assert selected == _select(changed) == {"XLK": 0.9, "BIL": 0.1}
    assert _select(returns * 0) == {"GLD": 0.9, "BIL": 0.1}


def test_signal_compares_total_return_not_only_price() -> None:
    # Given: XLK's distribution beats a GLD price rise while XLK price is flat.
    price, buy = _fixture()
    total = price.copy()
    total.iloc[buy - 2, 0] = 0.2
    price.iloc[buy - 2, 1] = 0.1
    total.iloc[buy - 2, 1] = 0.1
    day = pd.DatetimeIndex(price.index)[buy - 2].tz_convert(
        "America/New_York"
    ).date().isoformat()
    market = make_market(
        price, total, pd.Series(1000.0, index=price.index),
        {"XLK": pd.DataFrame({"ex_date": [day], "pay_date": [day]})},
    )

    # When: the signal receives both price and dated distribution returns.
    selected = monthly_xlk_gold_momentum(market, "2025-02-01", "2025-02-01")

    # Then: the distribution changes the selected sleeve.
    assert selected["2025-02"] == {"XLK": 0.9, "BIL": 0.1}


def test_sell_rebalance_rotates_old_xlk_into_gold() -> None:
    # Given: February selects XLK and March selects gold.
    returns, buy = _fixture()
    returns.iloc[buy - 2, 0] = 0.2
    returns.iloc[buy + 5, 1] = 0.5
    market = make_market(returns, returns, pd.Series(1000.0, index=returns.index), {})
    schedule = monthly_xlk_gold_momentum(market, "2025-02-01", "2025-03-01")

    # When: monthly orders use sell rebalancing rather than buy-only targets.
    result = run_portfolio_dca(market, PortfolioPlan(
        {"XLK": 0.9, "BIL": 0.1}, "2025-02-01", "2025-03-01",
        monthly_weights=schedule, rebalance="sell_rebalance",
    ))

    # Then: previously bought XLK is sold; both months have funded.
    assert schedule["2025-02"] == {"XLK": 0.9, "BIL": 0.1}
    assert schedule["2025-03"] == {"GLD": 0.9, "BIL": 0.1}
    assert result.contributions == 2
    assert result.rebalance_sale_proceeds_krw > 0
    assert result.final_weights["XLK"] == pytest.approx(0)
