from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.native_decisions import NativeDecision, NativePlan
from omq.engine.native_ledger import run_native_dca
from tests.test_native_ledger import fixed, market_fixture


@pytest.mark.parametrize("factor", [0.5, 2.0])
@pytest.mark.parametrize("fractional", [False, True])
def test_share_change_preserves_nav_and_pooled_basis(factor: float, fractional: bool) -> None:
    # Given: five $100 shares, followed by a pure share-unit change.
    market = market_fixture(first="2009-12-24", last="2010-02-05")
    action = kst_closes(pd.DatetimeIndex(["2010-01-05"]))[0]
    row = int(market.closes.get_indexer(pd.DatetimeIndex([action])).item())
    prices = np.full_like(market.price, 100.0)
    prices[row:, 0] /= factor
    factors = np.ones_like(prices)
    factors[row, 0] = factor
    market = replace(market, price=prices)
    plan = NativePlan(
        "2010-01", "2010-01", transaction_cost=0, fx_spread=0,
        fractional_shares=fractional, min_trade_usd=10,
    )
    # When: the original acquisition is still unsettled at the action.
    result = run_native_dca(
        market, plan, policy_factory=fixed(NativeDecision({"A": 1})),
        share_multipliers=factors,
    )
    # Then: neither the split nor cash-in-lieu creates an economic gain.
    assert result.terminal_krw == pytest.approx(500_000)
    assert result.capital_gain_krw == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(result.daily_nav_krw, 500_000)
    actions = [event for event in result.executions if event.kind == "split"]
    assert len(actions) == 1
    assert actions[0].share_multiplier == factor
    if not fractional:
        buys = [event for event in result.executions if event.kind == "buy"]
        assert all(event.shares == int(event.shares) for event in buys)
        if factor == 0.5:
            cash_in_lieu = [event for event in result.executions if event.kind == "sell" and event.at_kst == action]
            assert len(cash_in_lieu) == 1
            assert cash_in_lieu[0].shares == 0.5
            assert cash_in_lieu[0].fee_usd == 0


def test_action_does_not_halve_a_pre_action_dividend_entitlement() -> None:
    # Given: a 1% old-share dividend coincides with a two-for-one reverse split.
    market = market_fixture(
        dividends=(("2010-01-05", "2010-01-12", "A", 0.01),),
        first="2009-12-24", last="2010-02-05",
    )
    action = kst_closes(pd.DatetimeIndex(["2010-01-05"]))[0]
    row = int(market.closes.get_indexer(pd.DatetimeIndex([action])).item())
    prices = np.full_like(market.price, 100.0)
    prices[row:, 0] = 200.0
    factors = np.ones_like(prices)
    factors[row, 0] = 0.5
    # When
    result = run_native_dca(
        replace(market, price=prices),
        NativePlan("2010-01", "2010-01", transaction_cost=0, fx_spread=0, us_dividend_withholding=0),
        policy_factory=fixed(NativeDecision({"A": 1})), share_multipliers=factors,
    )
    # Then: old 5 shares * $100 * 1%, not post-action 2.5 shares * $100 * 1%.
    assert result.gross_dividends_krw == pytest.approx(5000)
