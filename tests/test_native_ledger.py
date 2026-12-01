from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.native_decisions import NativeDecision, NativePlan, NativePolicy, NativeSnapshot
from omq.engine.native_ledger import run_native_dca
from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, Rebalance, make_market, run_portfolio_dca,
)


def market_fixture(
    moves: tuple[tuple[str, str, float], ...] = (),
    dividends: tuple[tuple[str, str, str, float], ...] = (),
    *, first: str = "2024-10-25", last: str = "2025-04-04",
    fx_moves: tuple[tuple[str, float], ...] = (),
) -> PortfolioMarket:
    closes = kst_closes(pd.bdate_range(first, last))
    price = pd.DataFrame(0.0, index=closes, columns=["A", "B"])
    for day, ticker, change in moves:
        price.loc[kst_closes(pd.DatetimeIndex([day]))[0], ticker] = change
    total = price.copy()
    rows: dict[str, list[dict[str, str]]] = {}
    for ex, pay, ticker, rate in dividends:
        at = kst_closes(pd.DatetimeIndex([ex]))[0]
        total.loc[at, ticker] = next(
            (change for day, asset, change in moves if day == ex and asset == ticker), 0.0,
        ) + rate
        rows.setdefault(ticker, []).append({"ex_date": ex, "pay_date": pay})
    fx = pd.Series(1000.0, index=closes)
    for day, value in fx_moves:
        fx.loc[fx.index >= kst_closes(pd.DatetimeIndex([day]))[0]] = value
    return make_market(price, total, fx, {ticker: pd.DataFrame(row) for ticker, row in rows.items()})


def fixed(decision: NativeDecision) -> Callable[[], NativePolicy]:
    return lambda: lambda snapshot: decision


def scheduled(targets: dict[str, NativeDecision]) -> Callable[[], NativePolicy]:
    def policy(snapshot: NativeSnapshot) -> NativeDecision:
        return targets[snapshot.at_kst.strftime("%Y-%m")]
    return lambda: policy


def test_retained_krw_is_capital_without_cost_tax_or_fx_risk() -> None:
    # Given: prices and FX move violently, but every deposit stays in KRW.
    market = market_fixture(
        (("2025-02-10", "A", 1.0),), fx_moves=(("2025-02-12", 2000),),
    )
    # When
    result = run_native_dca(
        market, NativePlan("2025-02-01", "2025-03-01"),
        policy_factory=fixed(NativeDecision({}, krw_weight=1.0)),
    )
    # Then
    assert result.terminal_krw == result.paid_krw == 1_000_000
    assert result.xirr == result.vol == result.mdd == result.cvar95 == 0
    assert result.capital_gains_tax_krw == result.korean_dividend_tax_krw == 0
    assert {event.kind for event in result.executions} == {"funding"}
    np.testing.assert_allclose(result.daily_cash.krw_weight, 1)


def test_native_usd_cash_pays_only_actual_conversion_spreads() -> None:
    # Given: pure non-interest USD cash and flat FX.
    market = market_fixture()
    # When
    result = run_native_dca(
        market, NativePlan("2025-02-01", "2025-03-01"),
        policy_factory=fixed(NativeDecision({}, usd_weight=1.0)),
    )
    # Then
    assert result.terminal_krw == pytest.approx(1_000_000 / 1.005 * 0.995)
    assert not [event for event in result.executions if event.kind in ("buy", "sell")]
    assert result.capital_gains_tax_krw == 0


def test_mixed_cash_and_security_conserve_initial_capital() -> None:
    # Given: 60% A, 20% KRW, 20% USD, flat prices/FX.
    market = market_fixture()
    # When
    result = run_native_dca(
        market, NativePlan("2025-02-01", "2025-02-01"),
        policy_factory=fixed(NativeDecision({"A": 0.6}, krw_weight=0.2, usd_weight=0.2)),
    )
    # Then: every reduction in terminal cash is an audited fee, no cash is duplicated.
    fees = sum(event.fee_krw + 1000 * event.fee_usd for event in result.executions)
    assert result.terminal_krw + fees == pytest.approx(500_000)
    assert result.daily_weights is not None
    combined = result.daily_weights.sum(axis=1) + result.daily_cash[
        ["krw_weight", "usd_weight", "receivable_weight", "pending_sales_weight"]
    ].sum(axis=1)
    np.testing.assert_allclose(combined, 1)
    np.testing.assert_allclose(
        result.daily_cash.gross_assets_krw - result.daily_cash.tax_liability_krw,
        result.daily_nav_krw,
    )


def test_cash_weights_do_not_trigger_daily_currency_rebalancing() -> None:
    # Given: assets fall midmonth after a half-KRW allocation.
    market = market_fixture((("2025-02-10", "A", -0.5),))
    # When
    result = run_native_dca(
        market, NativePlan("2025-02-01", "2025-02-01"),
        policy_factory=fixed(NativeDecision({"A": 0.5}, krw_weight=0.5)),
    )
    # Then: target drift alone never authorizes another conversion.
    conversions = [event for event in result.executions if event.kind == "krw_to_usd"]
    assert len(conversions) == 1
    assert result.daily_cash.spendable_krw.min() == pytest.approx(250_000)


def test_usd_security_swap_does_not_reconvert_proceeds() -> None:
    # Given: sell A for B, neither tax nor a KRW target requires conversion.
    market = market_fixture()
    plan = NativePlan("2025-02-01", "2025-03-01", sell_band=0, capital_gains_rate=0)
    targets = {"2025-02": NativeDecision({"A": 1}), "2025-03": NativeDecision({"B": 1})}
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled(targets))
    # Then: exactly two funding exchanges and one terminal exchange.
    conversions = [event for event in result.executions if event.kind in ("krw_to_usd", "usd_to_krw")]
    assert [event.kind for event in conversions] == ["krw_to_usd", "krw_to_usd", "usd_to_krw"]
    assert result.final_weights["A"] == 0


def test_deferred_conversion_keeps_original_external_cashflows() -> None:
    # Given: February retains all funding, March converts half of accumulated KRW.
    market = market_fixture(fx_moves=(("2025-02-15", 2000),))
    plan = NativePlan("2025-02-01", "2025-03-01", rebalance="buy_underweight")
    targets = {
        "2025-02": NativeDecision({"A": 1}, convert_krw_fraction=0),
        "2025-03": NativeDecision({"A": 1}, convert_krw_fraction=0.5),
    }
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled(targets))
    # Then
    flows = [(flow.at_kst, flow.amount_krw) for flow in result.cashflows if flow.kind == "contribution"]
    assert flows == [
        (pd.Timestamp("2025-02-03 09:00", tz="Asia/Seoul"), -500_000),
        (pd.Timestamp("2025-03-03 09:00", tz="Asia/Seoul"), -500_000),
    ]
    assert result.decisions[1].snapshot.spendable_krw == 1_000_000
    converted = [event.amount_krw for event in result.executions if event.kind == "krw_to_usd"]
    assert converted == [500_000]
    assert result.terminal_krw == pytest.approx(500_000 + 500_000 / 1.005 / 1.001 * 0.999 * 0.995)


def test_twr_uses_literal_funding_despite_lagged_fx_quote() -> None:
    # Given: FX doubles on March execution; the funding quote is still 1000.
    market = market_fixture(fx_moves=(("2025-03-03", 2000),))
    plan = NativePlan(
        "2025-02-01", "2025-03-01", transaction_cost=0, fx_spread=0,
        capital_gains_rate=0,
    )
    # When
    native = run_native_dca(market, plan, policy_factory=fixed(NativeDecision({"A": 1})))
    legacy = run_portfolio_dca(market, PortfolioPlan(
        {"A": 1}, plan.first_month, plan.last_month, capital_gains_rate=0,
    ))
    # Then: 2m NAV minus the real 500k contribution, on 500k previous NAV.
    close = kst_closes(pd.DatetimeIndex(["2025-03-03"]))[0]
    assert native.daily_twr_krw.loc[close] == pytest.approx(2)
    assert legacy.daily_twr_krw.loc[close] == pytest.approx(1)
    assert native.terminal_krw == legacy.terminal_krw
    assert native.xirr == legacy.xirr


@pytest.mark.parametrize("rebalance", ["buy_underweight", "pro_rata", "sell_rebalance"])
def test_zero_cash_legacy_parity_dividends_sales_and_year_boundary(rebalance: Rebalance) -> None:
    # Given: gain, later loss, payment after exit, and a late terminal dividend.
    market = market_fixture(
        (("2024-11-15", "A", 1.0), ("2025-01-15", "B", -0.2)),
        (("2024-11-20", "2024-12-09", "A", 0.03),
         ("2025-01-28", "2025-02-10", "B", 0.02)),
    )
    targets = {"2024-11": {"A": 1.0}, "2024-12": {"B": 1.0}, "2025-01": {"B": 1.0}}
    native_plan = NativePlan(
        "2024-11-01", "2025-01-01", rebalance=rebalance, fx_spread=0,
        annual_gain_exemption_krw=100_000, sell_band=0,
    )
    legacy_plan = PortfolioPlan(
        {"A": 1}, native_plan.first_month, native_plan.last_month, rebalance=rebalance,
        monthly_weights=targets, transaction_cost=0.001, annual_gain_exemption_krw=100_000,
        record_weights=True,
    )
    # When
    native = run_native_dca(
        market, native_plan, policy_factory=scheduled({
            month: NativeDecision(weights) for month, weights in targets.items()
        }),
    )
    legacy = run_portfolio_dca(market, legacy_plan)
    # Then
    for field in (
        "terminal_krw", "xirr", "capital_gains_tax_krw", "capital_gain_krw",
        "korean_dividend_tax_krw", "gross_dividends_krw", "dividends_after_sale_krw",
        "rebalance_sale_proceeds_krw", "vol", "mdd", "cvar95",
    ):
        assert getattr(native, field) == pytest.approx(getattr(legacy, field)), field
    assert native.realized_gain_by_year_krw == pytest.approx(legacy.realized_gain_by_year_krw)
    np.testing.assert_allclose(native.daily_twr_krw, legacy.daily_twr_krw, atol=1e-14)
    assert native.daily_weights is not None and legacy.daily_weights is not None
    np.testing.assert_allclose(native.daily_weights, legacy.daily_weights, atol=1e-14)


def test_pooled_basis_and_same_year_loss_release_tax_reserve() -> None:
    # Given: A doubles, then the B reinvestment loses half its value.
    market = market_fixture((("2025-02-10", "A", 1), ("2025-03-10", "B", -0.5)))
    plan = NativePlan(
        "2025-02-01", "2025-03-01", monthly_krw=1_000_000,
        transaction_cost=0, fx_spread=0, sell_band=0, annual_gain_exemption_krw=0,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled({
        "2025-02": NativeDecision({"A": 1}), "2025-03": NativeDecision({"B": 1}),
    }))
    # Then: 220k reserve is safe from B's loss and final tax nets to zero.
    assert result.daily_cash.tax_reserve_krw.max() == pytest.approx(220_000)
    assert result.capital_gain_krw == pytest.approx(-390_000)
    assert result.capital_gains_tax_krw == 0
    assert result.terminal_krw == pytest.approx(1_610_000)


def test_partial_sale_removes_proportional_pooled_basis() -> None:
    # Given: one million buys A; A doubles; next month targets half A and B.
    market = market_fixture((("2024-12-16", "A", 1),))
    plan = NativePlan(
        "2024-12-01", "2025-01-01", monthly_krw=1_000_000, transaction_cost=0,
        fx_spread=0, sell_band=0, annual_gain_exemption_krw=200_000,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled({
        "2024-12": NativeDecision({"A": 1}),
        "2025-01": NativeDecision({"A": 0.5, "B": 0.5}),
    }))
    # Then
    sales = [event for event in result.executions if event.kind == "sale_settlement"]
    assert sales[0].basis_krw == pytest.approx(250_000)
    assert result.rebalance_sale_proceeds_krw == pytest.approx(500_000)
    assert result.capital_gains_tax_by_year_krw == {2025: pytest.approx(176_000)}


def test_sale_proceeds_remain_unavailable_through_settlement_close() -> None:
    # Given: B doubles on sale day then halves on settlement day.
    market = market_fixture((("2025-03-03", "B", 1), ("2025-03-04", "B", -0.5)))
    plan = NativePlan(
        "2025-02-01", "2025-03-01", monthly_krw=1_000_000,
        transaction_cost=0, fx_spread=0, sell_band=0,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled({
        "2025-02": NativeDecision({"A": 1}), "2025-03": NativeDecision({"B": 1}),
    }))
    # Then: contribution buys at 2, pending proceeds buy at 1 only on March 5.
    assert result.terminal_krw == pytest.approx(1_500_000)
    for day in ("2025-03-03", "2025-03-04"):
        close = kst_closes(pd.DatetimeIndex([day]))[0]
        assert result.daily_cash.loc[close, "pending_sales_usd"] == pytest.approx(1000)
    purchases = [event for event in result.executions if event.kind == "buy" and event.ticker == "B"]
    assert purchases[-1].at_kst == kst_closes(pd.DatetimeIndex(["2025-03-05"]))[0]


def test_tax_reserve_conversion_spread_is_real_cash_cost() -> None:
    # Given: a taxable rotation with no retained KRW to fund the reserve.
    market = market_fixture((("2025-02-10", "A", 1),))
    plan = NativePlan(
        "2025-02-01", "2025-03-01", transaction_cost=0,
        sell_band=0, annual_gain_exemption_krw=0,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled({
        "2025-02": NativeDecision({"A": 1}), "2025-03": NativeDecision({"B": 1}),
    }))
    # Then: a separate USD->KRW reserve conversion covers tax and spread.
    conversions = [event for event in result.executions if event.kind == "usd_to_krw"]
    assert len(conversions) == 2
    expected_tax = 500_000 / 1.005 * 0.22
    assert conversions[0].amount_krw == pytest.approx(expected_tax)
    assert conversions[0].fee_krw == pytest.approx(expected_tax / 0.995 * 0.005)


def test_switch_to_native_krw_routes_only_settled_sales() -> None:
    # Given: March exits A into KRW, including the original March contribution.
    market = market_fixture()
    plan = NativePlan("2025-02-01", "2025-03-01", sell_band=0)
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled({
        "2025-02": NativeDecision({"A": 1}),
        "2025-03": NativeDecision({}, krw_weight=1),
    }))
    # Then
    conversions = [event for event in result.executions if event.kind == "usd_to_krw"]
    assert len(conversions) == 1
    assert conversions[0].at_kst > kst_closes(pd.DatetimeIndex(["2025-03-04"]))[0]
    assert result.terminal_krw == pytest.approx(500_000 + 500_000 / 1.005 / 1.001 * 0.999 * 0.995)


def test_late_large_dividend_preserves_financial_income_tax_dates() -> None:
    # Given: a >20m distribution payable next year, after liquidation.
    market = market_fixture(dividends=(("2024-12-20", "2025-01-10", "A", 1.0),))
    plan = NativePlan(
        "2024-12-01", "2024-12-01", monthly_krw=30_000_000,
        transaction_cost=0, fx_spread=0, other_comprehensive_krw=100_000_000,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=fixed(NativeDecision({"A": 1})))
    # Then: late dividends are not also inside liquidation cash.
    assert result.terminal_krw == pytest.approx(55_500_000)
    assert result.dividends_after_sale_krw == pytest.approx(25_500_000)
    tax = [flow for flow in result.cashflows if flow.kind == "dividend_tax"]
    assert len(tax) == 1 and tax[0].amount_krw < 0
    assert tax[0].at_kst == pd.Timestamp("2026-05-31 09:00", tz="Asia/Seoul")


def test_payment_before_funding_is_not_spent_twice() -> None:
    # Given: a payment occurs between Friday close and Monday KST funding.
    market = market_fixture(dividends=(("2025-02-28", "2025-03-02", "A", 0.1),))
    plan = NativePlan(
        "2025-02-01", "2025-03-01", transaction_cost=0, fx_spread=0,
        capital_gains_rate=0, korean_dividend_tax=False,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=fixed(NativeDecision({"A": 1})))
    # Then: 42.5 USD paid is visible to policy, but has exactly one DRIP use.
    assert result.decisions[1].snapshot.spendable_usd == pytest.approx(42.5)
    assert result.terminal_krw == pytest.approx(1_042_500)
    buys = [event.amount_usd for event in result.executions if event.kind == "buy"]
    assert sum(buys) == pytest.approx(1042.5)


def test_known_dividend_can_be_retained_as_krw_without_duplicate_drip() -> None:
    # Given: cash arrives before the decision to retain all new money in KRW.
    market = market_fixture(dividends=(("2025-02-28", "2025-03-02", "A", 0.1),))
    plan = NativePlan(
        "2025-02-01", "2025-03-01", rebalance="buy_underweight",
        transaction_cost=0, fx_spread=0, capital_gains_rate=0,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled({
        "2025-02": NativeDecision({"A": 1}),
        "2025-03": NativeDecision({}, krw_weight=1),
    }))
    # Then: the new decision may use known USD cash; the old DRIP cannot reuse it.
    assert result.terminal_krw == pytest.approx(1_042_500)
    assert result.daily_cash.iloc[-1]["spendable_krw"] == pytest.approx(542_500)


def test_default_sell_band_is_ten_percentage_points() -> None:
    # Given: A quintupled after an equal-weight first purchase.
    market = market_fixture((("2025-02-10", "A", 4),))
    plan = NativePlan(
        "2025-02-01", "2025-03-01", transaction_cost=0, fx_spread=0,
        monthly_krw=1_000_000, capital_gains_rate=0,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=fixed(NativeDecision({"A": 0.5, "B": 0.5})))
    # Then: 500k overweight less 10% of the 4m NAV gives a 100k sale.
    assert result.rebalance_sale_proceeds_krw == pytest.approx(100_000)


def test_nonzero_cost_legacy_terminal_parity_without_tax_reserve_conversion() -> None:
    # Given: a rotation with both actual transaction costs, but no tax conversion.
    market = market_fixture(fx_moves=(("2025-03-03", 1200), ("2025-03-05", 1500)))
    plan = NativePlan("2025-02-01", "2025-03-01", sell_band=0, capital_gains_rate=0)
    schedule = {"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}}
    # When
    native = run_native_dca(market, plan, policy_factory=scheduled({
        month: NativeDecision(target) for month, target in schedule.items()
    }))
    legacy = run_portfolio_dca(market, PortfolioPlan(
        {"A": 1}, plan.first_month, plan.last_month, rebalance="sell_rebalance",
        monthly_weights=schedule, capital_gains_rate=0,
        transaction_cost=0.001, fx_spread=0.005,
    ))
    # Then: changing TWR accounting does not silently change executions/XIRR.
    assert native.terminal_krw == pytest.approx(legacy.terminal_krw)
    assert native.capital_gain_krw == pytest.approx(legacy.capital_gain_krw)
    assert native.xirr == pytest.approx(legacy.xirr)


def test_t3_sale_of_unsettled_drip_finalizes_removed_basis_once() -> None:
    # Given: Dec 30 DRIP settles Jan 4, after a Jan 2 sale is already traded.
    market = market_fixture(
        dividends=(("2016-12-29", "2016-12-30", "A", 0.1),),
        first="2016-11-25", last="2017-02-08",
        fx_moves=(("2017-01-04", 2000),),
    )
    plan = NativePlan(
        "2016-12-01", "2017-01-01", transaction_cost=0, fx_spread=0, sell_band=0,
        annual_gain_exemption_krw=0,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=scheduled({
        "2016-12": NativeDecision({"A": 1}),
        "2017-01": NativeDecision({}, krw_weight=1),
    }))
    # Then: 500k settled basis + 42.5 USD * 2000 final DRIP basis, not 542.5k.
    snapshot = result.decisions[1].snapshot
    assert snapshot.basis_finalized_krw["A"] == pytest.approx(500_000)
    assert snapshot.basis_provisional_krw["A"] == pytest.approx(42_500)
    sale = next(event for event in result.executions if event.kind == "sale_settlement")
    assert sale.basis_krw == pytest.approx(585_000)
    assert result.capital_gain_krw == pytest.approx(500_000)
    assert result.capital_gains_tax_krw == pytest.approx(110_000)
    assert result.terminal_krw == pytest.approx(1_475_000)


def test_whole_shares_round_at_actual_fill_price_and_keep_change() -> None:
    # Given: actual dollar prices are 100 before decision, 120 at the fill.
    market = market_fixture((("2025-02-03", "A", 0.2),))
    market = replace(market, price=market.price * 100)
    plan = NativePlan(
        "2025-02-01", "2025-02-01", fractional_shares=False,
        min_trade_usd=10, transaction_cost=0.003, fx_spread=0, capital_gains_rate=0,
    )
    # When
    result = run_native_dca(market, plan, policy_factory=fixed(NativeDecision({"A": 1})))
    # Then: floor(500 / (120 * 1.003)) = 4, not 5 based on the prior close.
    buys = [event for event in result.executions if event.kind == "buy"]
    assert len(buys) == 1
    assert buys[0].shares == 4
    assert buys[0].amount_usd == pytest.approx(481.44)
    assert result.daily_cash.iloc[0]["spendable_usd"] == pytest.approx(18.56)
    assert result.terminal_krw == pytest.approx(497_120)


def test_minimum_trade_skips_small_security_order_without_losing_usd() -> None:
    # Given: an allocation of $5 to B falls below the $10 minimum.
    market = market_fixture()
    plan = NativePlan("2025-02-01", "2025-02-01", min_trade_usd=10, transaction_cost=0, fx_spread=0)
    # When
    result = run_native_dca(market, plan, policy_factory=fixed(NativeDecision({"A": 0.99, "B": 0.01})))
    # Then: B is never traded; its $5 remains in native USD cash.
    assert not [event for event in result.executions if event.ticker == "B"]
    assert result.daily_cash.iloc[0]["spendable_usd"] == pytest.approx(5)
    assert result.terminal_krw == pytest.approx(500_000)


def test_whole_share_sells_round_and_terminal_liquidates_small_remainder() -> None:
    # Given: 4 shares at $120; next decision asks to sell less than one share.
    market = market_fixture()
    market = replace(market, price=market.price * 120)
    dates = tuple(pd.Timestamp(day, tz="Asia/Seoul") for day in (
        "2025-02-03 09:00", "2025-02-10 09:00",
    ))
    plan = NativePlan(
        "2025-02-01", "2025-02-01", decision_dates=dates, fractional_shares=False,
        min_trade_usd=10, transaction_cost=0, fx_spread=0, sell_band=0,
    )
    def policy(snapshot: NativeSnapshot) -> NativeDecision:
        return (
            NativeDecision({"A": 1}) if snapshot.at_kst == dates[0]
            else NativeDecision({"A": 0.9}, krw_weight=0.1)
        )
    # When
    result = run_native_dca(market, plan, policy_factory=lambda: policy)
    # Then: only forced liquidation sells; rounding leaves no fractional shares.
    sales = [event for event in result.executions if event.kind == "sell"]
    assert len(sales) == 1 and sales[0].shares == 4
    assert result.rebalance_sale_proceeds_krw == 0
    assert result.terminal_krw == pytest.approx(500_000)


def test_generic_eight_asset_universe_has_no_fixed_ticker_contract() -> None:
    # Given: eight arbitrary USD-priced assets.
    closes = kst_closes(pd.bdate_range("2025-01-27", "2025-03-05"))
    tickers = [f"ETF{i}" for i in range(8)]
    returns = pd.DataFrame(0.0, index=closes, columns=tickers)
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    plan = NativePlan("2025-02-01", "2025-02-01", transaction_cost=0, fx_spread=0)
    # When
    result = run_native_dca(
        market, plan, policy_factory=fixed(NativeDecision(dict.fromkeys(tickers, 1 / 8))),
    )
    # Then
    assert result.final_weights == dict.fromkeys(tickers, 1 / 8)
    assert result.terminal_krw == pytest.approx(500_000)
