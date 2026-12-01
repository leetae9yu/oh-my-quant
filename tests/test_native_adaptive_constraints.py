from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.native_accounting import NativeBook, Purchase
from omq.engine.native_constraints import (
    NativeBuyRestriction, NativeMandatoryExit, settled_collateral_krw,
)
from omq.engine.native_decisions import NativeDecision, NativePlan, PendingEvent
from omq.engine.native_ledger import run_native_dca
from tests.test_native_ledger import fixed, market_fixture


@pytest.mark.parametrize("cash,expected", [(9_999_999.0, "QQQ"), (10_000_000.0, "QLD")])
def test_eligibility_boundary_uses_actual_deposit(cash: float, expected: str) -> None:
    # Given: exact threshold cash, with no synthetic initial deposit.
    market = replace(market_fixture(), tickers=("QLD", "QQQ"))
    plan = NativePlan("2025-02", "2025-02", monthly_krw=cash, transaction_cost=0, fx_spread=0)
    # When
    result = run_native_dca(
        market, plan, policy_factory=fixed(NativeDecision({"QLD": 1})),
        buy_restrictions=(NativeBuyRestriction("QLD", "QQQ"),),
    )
    # Then
    assert [e.ticker for e in result.executions if e.kind == "buy"] == [expected]
    assert result.paid_krw == result.terminal_krw == cash
    assert sum(e.amount_krw for e in result.executions if e.kind == "funding") == cash


def test_collateral_excludes_unsettled_purchases_pending_sales_and_reserves() -> None:
    # Given: 100 QLD shares, of which 40 are provisional; plenty of excluded assets.
    market = replace(market_fixture(), tickers=("QLD", "QQQ"))
    result = run_native_dca(
        market, NativePlan("2025-02", "2025-02"),
        policy_factory=fixed(NativeDecision({}, krw_weight=1)),
    )
    original = result.decisions[0].snapshot
    event = PendingEvent(
        "purchase", original.at_kst, original.at_kst + pd.Timedelta(days=2),
        "QLD", 4_000, shares=40,
    )
    snapshot = replace(
        original, shares={"QLD": 100, "QQQ": 20}, prices_usd={"QLD": 100, "QQQ": 200},
        spendable_krw=2_000_000, spendable_usd=1000, tax_reserve_krw=8_000_000,
        blocked_usd=9_000, receivable_usd={"QLD": 5000, "QQQ": 0},
        pending_events=(event, replace(event, kind="sale", amount_usd=100_000)),
    )
    # When
    collateral = settled_collateral_krw(snapshot, committed_usd=100)
    # Then: QLD is credited too, but only 60 settled shares. Exactly 9.9m.
    assert collateral == pytest.approx(2_000_000 + 900_000 + 0.7 * (6000 + 4000) * 1000)


@pytest.mark.parametrize("cash,expected", [(10_000_000, "QQQ"), (15_000_000, "QLD")])
def test_mechanical_qld_reinvestment_rechecks_settled_collateral(cash: int, expected: str) -> None:
    # Given: initial cash allows QLD, but after investment only 70% is credited.
    market = market_fixture(dividends=(("2025-02-10", "2025-02-11", "A", 0.01),))
    market = replace(market, tickers=("QLD", "QQQ"))
    plan = NativePlan("2025-02", "2025-02", monthly_krw=cash, transaction_cost=0,
                      fx_spread=0, us_dividend_withholding=0)
    # When
    result = run_native_dca(
        market, plan, policy_factory=fixed(NativeDecision({"QLD": 1})),
        buy_restrictions=(NativeBuyRestriction("QLD", "QQQ"),),
    )
    # Then: no new alpha call or forced sale, just a purchase mapping if needed.
    buys = [e for e in result.executions if e.kind == "buy"]
    assert [e.ticker for e in buys] == ["QLD", expected]
    assert len(result.decisions) == 1
    assert not [e for e in result.executions if e.kind == "sell" and e.at_kst < result.liquidation_at_kst]
    assert sum(e.amount_usd for e in buys) == pytest.approx(cash / 1000 * 1.01)


def test_mechanical_purchase_never_credits_provisional_qld() -> None:
    # Given: T+3, QLD is still provisional when a same-week dividend is paid.
    market = market_fixture(
        dividends=(("2016-09-02", "2016-09-02", "A", 0.01),),
        first="2016-08-25", last="2016-10-07",
    )
    market = replace(market, tickers=("QLD", "QQQ"))
    plan = NativePlan("2016-09", "2016-09", monthly_krw=15_000_000,
                      transaction_cost=0, fx_spread=0, us_dividend_withholding=0)
    # When
    result = run_native_dca(
        market, plan, policy_factory=fixed(NativeDecision({"QLD": 1})),
        buy_restrictions=(NativeBuyRestriction("QLD", "QQQ"),),
    )
    # Then: settled securities would qualify, provisional ones do not.
    buys = [e for e in result.executions if e.kind == "buy"]
    assert [e.ticker for e in buys] == ["QLD", "QQQ"]
    assert buys[0].due_at_kst is not None
    assert buys[1].at_kst < buys[0].due_at_kst


@pytest.mark.parametrize("price_change", [-0.99, 1.0])
def test_mandatory_exit_only_sells_named_asset_and_protects_cash(price_change: float) -> None:
    # Given: tiny or taxable XLF holdings; external sell restrictions cannot veto exit.
    market = market_fixture(
        moves=(("2016-09-06", "A", price_change),),
        first="2016-08-25", last="2016-10-07",
    )
    market = replace(market, tickers=("XLF", "QQQ"), price=market.price * 100)
    decision = pd.Timestamp("2016-09-07 09:00", tz="Asia/Seoul")
    end = pd.Timestamp("2016-09-23 23:59:59.999999999", tz="America/New_York").tz_convert("Asia/Seoul")
    plan = NativePlan(
        "2016-09", "2016-09", transaction_cost=0.001, fx_spread=0.005,
        sell_band=0.9, min_trade_usd=10, sellable=(), annual_gain_exemption_krw=0,
    )
    # When
    result = run_native_dca(
        market, plan, policy_factory=fixed(NativeDecision({"XLF": 0.5, "QQQ": 0.5})),
        mandatory_exits=(NativeMandatoryExit("XLF", decision, end),),
    )
    # Then: one isolated mandatory sale at the first strictly later close.
    forced = [e for e in result.executions if e.kind == "sell" and e.mandatory]
    assert len(forced) == 1 and forced[0].ticker == "XLF"
    expected_close = market.closes[int(market.closes.searchsorted(decision, side="right"))]
    assert forced[0].at_kst == expected_close
    assert forced[0].fee_usd > 0
    first = next(e for e in result.executions if e.kind == "buy" and e.ticker == "XLF")
    assert forced[0].shares == first.shares
    assert not [e for e in result.executions if e.kind == "buy" and decision <= e.at_kst <= end]
    assert not [e for e in result.executions if e.kind == "sell" and e.ticker == "QQQ"
                and e.at_kst < result.liquidation_at_kst]
    ex_close = kst_closes(pd.DatetimeIndex(["2016-09-19"]))[0]
    assert result.daily_weights is not None
    assert result.daily_weights.loc[ex_close, "XLF"] == 0
    ex_row = int(result.daily_cash.index.get_indexer(pd.DatetimeIndex([ex_close])).item())
    assert result.daily_cash["blocked_usd"].to_numpy(dtype=float).item(ex_row) > 0
    assert result.daily_cash.loc[ex_close, "spendable_usd"] == pytest.approx(0, abs=1e-8)
    assert result.gross_dividends_krw == 0
    assert len(result.decisions) == 1
    assert (result.daily_cash["tax_reserve_krw"] > 0).loc[ex_close] == (price_change > 0)


def test_mandatory_exit_liquidates_fractional_dust_and_preserves_basis() -> None:
    # Given: fractional inventory in a whole-share account, below minimum notional.
    market = market_fixture()
    book = NativeBook.empty(2)
    book.shares[0] = 0.25
    book.basis[0] = 100.0
    t = 10
    book.purchases.append(Purchase(0, market.closes[t - 1], market.closes[t + 1], 0.1, 0.1, 1000))
    quantities = book.shares.copy()
    plan = NativePlan("2025-02", "2025-02", fractional_shares=False, min_trade_usd=10)
    # When
    book.sell(quantities, market, plan, t, mandatory=True)
    # Then: neither shares nor pooled/provisional basis disappear through rounding.
    assert book.shares[0] == book.basis[0] == 0
    assert book.purchases[0].remaining_shares == book.purchases[0].remaining_usd == 0
    assert book.sales[0].shares == 0.25
    assert book.sales[0].finalized_basis == 100
    assert book.sales[0].provisional_basis[0].usd == 0.1
    assert book.audit[0].mandatory


def test_blocked_sale_cash_survives_terminal_before_release() -> None:
    # Given: forced-sale proceeds are still protected at the end of the account.
    market = replace(market_fixture(), tickers=("XLF", "QQQ"))
    decision = pd.Timestamp("2025-02-10 09:00", tz="Asia/Seoul")
    block = NativeMandatoryExit("XLF", decision, pd.Timestamp("2025-03-31", tz="Asia/Seoul"))
    # When
    result = run_native_dca(
        market, NativePlan("2025-02", "2025-02", transaction_cost=0, fx_spread=0),
        policy_factory=fixed(NativeDecision({"XLF": 1})), mandatory_exits=(block,),
    )
    # Then: terminal redemption includes protected cash, without fake investments.
    assert result.daily_cash.iloc[-1]["blocked_usd"] == 500
    assert result.terminal_krw == 500_000
    np.testing.assert_allclose(result.daily_nav_krw, 500_000)


def test_buy_block_applies_to_decisions_and_paid_distributions() -> None:
    # Given: a pre-exit dividend pays during the block, with a new decision too.
    market = market_fixture(
        dividends=(("2016-09-06", "2016-09-12", "A", 0.01),),
        first="2016-08-25", last="2016-10-07",
    )
    market = replace(market, tickers=("XLF", "QQQ"))
    decision = pd.Timestamp("2016-09-07 09:00", tz="Asia/Seoul")
    end = pd.Timestamp("2016-09-23 23:59:59.999999999", tz="America/New_York")
    dates = tuple(pd.Timestamp(d, tz="Asia/Seoul") for d in (
        "2016-09-01 09:00", "2016-09-14 09:00",
    ))
    plan = NativePlan("2016-09", "2016-09", decision_dates=dates, rebalance="buy_underweight",
                      transaction_cost=0, fx_spread=0)
    # When
    result = run_native_dca(
        market, plan, policy_factory=fixed(NativeDecision({"XLF": 1})),
        mandatory_exits=(NativeMandatoryExit("XLF", decision, end),),
    )
    # Then: both old DRIP and new buy are blocked; all cash remains accounted for.
    assert len([e for e in result.executions if e.kind == "buy"]) == 1
    rejected = [e for e in result.executions if e.kind == "buy_restriction"]
    assert len(rejected) == 2
    assert all(e.ticker == "XLF" for e in rejected)
    assert result.terminal_krw == pytest.approx(504_250)


def test_execution_price_and_fx_do_not_rewrite_decision_eligibility() -> None:
    # Given: initial eligibility is only known cash, before the first execution.
    market = replace(market_fixture(), tickers=("QLD", "QQQ"))
    cutoff = pd.Timestamp("2025-02-03 09:00", tz="Asia/Seoul")
    future = market.closes > cutoff
    prices, fx, fx_values = market.price.copy(), market.fx_close.copy(), market.fx_values.copy()
    prices[future] *= 3
    fx[future] *= 2
    fx_values[future] *= 2
    plan = NativePlan("2025-02", "2025-02", monthly_krw=9_999_999)
    # When
    results = [
        run_native_dca(
            m, plan, policy_factory=fixed(NativeDecision({"QLD": 1})),
            buy_restrictions=(NativeBuyRestriction("QLD", "QQQ"),),
        ) for m in (market, replace(market, price=prices, fx_close=fx, fx_values=fx_values))
    ]
    # Then: fill sizes change but the causal restriction and snapshot do not.
    assert results[0].decisions == results[1].decisions
    restrictions = [[e for e in r.executions if e.kind == "buy_restriction"] for r in results]
    assert restrictions[0] == restrictions[1]
    assert all([e.ticker for e in r.executions if e.kind == "buy"] == ["QQQ"] for r in results)
