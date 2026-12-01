from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.native_decisions import (
    NativeDecision, NativeLedgerError, NativePlan, NativePolicy, NativeSnapshot,
)
from omq.engine.native_ledger import run_native_dca
from omq.engine.portfolio_dca import PortfolioMarket, make_market


def decision_market() -> PortfolioMarket:
    closes = kst_closes(pd.bdate_range("2024-11-25", "2025-02-07"))
    price = pd.DataFrame(0.0, index=closes, columns=["A"])
    total = price.copy()
    total.loc[kst_closes(pd.DatetimeIndex(["2024-12-30"]))[0], "A"] = 0.1
    pays = {"A": pd.DataFrame({"ex_date": ["2024-12-30"], "pay_date": ["2024-12-31"]})}
    return make_market(price, total, pd.Series(1000.0, index=closes), pays)


def test_snapshot_is_at_actual_funding_and_basis_is_provisional() -> None:
    # Given: Dec 31 DRIP is still unsettled at Jan 1 09:00 KST funding.
    market = decision_market()
    plan = NativePlan("2024-12-01", "2025-01-01", transaction_cost=0, fx_spread=0)
    # When
    result = run_native_dca(market, plan, policy_factory=lambda: lambda s: NativeDecision({"A": 1}))
    # Then: the future Jan 2 close/settlement basis is not in finalized basis.
    snap = result.decisions[1].snapshot
    assert snap.at_kst == pd.Timestamp("2025-01-01 09:00", tz="Asia/Seoul")
    assert snap.prior_close_at_kst == kst_closes(pd.DatetimeIndex(["2024-12-31"]))[0]
    assert snap.basis_finalized_krw["A"] == pytest.approx(500_000)
    assert snap.basis_provisional_krw["A"] == pytest.approx(42_500)
    assert snap.total_contributed_krw == 1_000_000
    assert any(event.kind == "purchase" for event in snap.pending_events)


def test_future_prices_dividends_and_settlement_fx_cannot_change_snapshot() -> None:
    # Given: perturb every future price/FX, including pending DRIP settlement FX.
    market = decision_market()
    cutoff = pd.Timestamp("2025-01-01 09:00", tz="Asia/Seoul")
    future = market.closes > cutoff
    price = market.price.copy()
    price[future] *= 1.3
    fx_close = market.fx_close.copy()
    fx_values = market.fx_values.copy()
    fx_close[future] = 2000
    fx_values[future] = 2000
    mutated = replace(market, price=price, fx_close=fx_close, fx_values=fx_values)
    plan = NativePlan("2024-12-01", "2025-01-01")
    def factory() -> NativePolicy:
        return lambda snapshot: NativeDecision({"A": 1})
    # When
    base = run_native_dca(market, plan, policy_factory=factory)
    changed = run_native_dca(mutated, plan, policy_factory=factory)
    # Then: future settlement affects eventual accounting, never prior policy input.
    assert base.decisions == changed.decisions
    assert base.terminal_krw != changed.terminal_krw
    assert base.capital_gain_krw != changed.capital_gain_krw


def test_decision_and_snapshot_mappings_do_not_alias_mutable_inputs() -> None:
    # Given: a target copied at construction.
    source = {"A": 1.0}
    decision = NativeDecision(source)
    source["A"] = 0
    market = decision_market()
    # When
    result = run_native_dca(
        market, NativePlan("2024-12-01", "2025-01-01"),
        policy_factory=lambda: lambda snapshot: decision,
    )
    # Then: neither original mapping mutation nor a policy can rewrite history.
    assert decision.security_weights["A"] == 1
    snapshot = result.decisions[0].snapshot
    assert isinstance(snapshot.shares, MappingProxyType)
    assert not hasattr(snapshot.shares, "__setitem__")
    with pytest.raises(FrozenInstanceError):
        setattr(snapshot, "spendable_krw", 0)
    assert snapshot.shares["A"] == 0


def test_policy_factory_restarts_monthly_state_for_each_run() -> None:
    # Given: each instance alternates native cash then A.
    created: list[list[pd.Timestamp]] = []

    def factory() -> NativePolicy:
        calls: list[pd.Timestamp] = []
        created.append(calls)

        def policy(snapshot: NativeSnapshot) -> NativeDecision:
            calls.append(snapshot.at_kst)
            return NativeDecision({}, krw_weight=1) if len(calls) == 1 else NativeDecision({"A": 1})
        return policy

    market = decision_market()
    plan = NativePlan("2024-12-01", "2025-01-01")
    # When
    a = run_native_dca(market, plan, policy_factory=factory)
    b = run_native_dca(market, plan, policy_factory=factory)
    # Then
    assert len(created) == 2
    assert len(created[0]) == len(created[1]) == 2
    assert a.decisions == b.decisions
    assert a.terminal_krw == b.terminal_krw


@pytest.mark.parametrize("decision", [
    NativeDecision({"A": -1}, krw_weight=2),
    NativeDecision({"A": float("nan")}),
    NativeDecision({"unknown": 1}),
    NativeDecision({"A": 0.5}),
    NativeDecision({"A": 1}, convert_krw_fraction=0.5),
])
def test_invalid_targets_raise_typed_error_without_fallback(decision: NativeDecision) -> None:
    # Given
    market = decision_market()
    # When / Then
    with pytest.raises(NativeLedgerError):
        _ = run_native_dca(
            market, NativePlan("2024-12-01", "2025-01-01"),
            policy_factory=lambda: lambda snapshot: decision,
        )


def test_execution_close_dividend_is_not_known_at_funding() -> None:
    # Given: January's execution close creates a new distribution.
    market = decision_market()
    dividend = market.dividend.copy()
    at = kst_closes(pd.DatetimeIndex(["2025-01-01"]))[0]
    pos = int(market.closes.searchsorted(at))
    dividend[pos, 0] = 0.3
    mutated = replace(market, dividend=dividend, payment={
        **market.payment, (pos, 0): kst_closes(pd.DatetimeIndex(["2025-01-10"]))[0],
    })
    plan = NativePlan("2024-12-01", "2025-01-01")
    # When
    result = run_native_dca(mutated, plan, policy_factory=lambda: lambda s: NativeDecision({"A": 1}))
    # Then
    snap = result.decisions[1].snapshot
    assert snap.gross_dividends_by_year_krw == {2024: pytest.approx(500_000 / 1.005 / 1.001 * 0.1)}
    assert snap.receivable_usd["A"] == 0
    assert all(event.trade_at_kst < snap.at_kst for event in snap.pending_events)


def test_future_payment_fx_and_unearned_dividend_do_not_leak() -> None:
    # Given: an earned but unpaid dividend, and another future ex-date.
    market = decision_market()
    earned_pos = int(market.closes.searchsorted(kst_closes(pd.DatetimeIndex(["2024-12-30"]))[0]))
    payment = {
        (earned_pos, 0): kst_closes(pd.DatetimeIndex(["2025-01-10"]))[0],
    }
    baseline = replace(market, payment=payment)
    future = market.closes > pd.Timestamp("2025-01-01 09:00", tz="Asia/Seoul")
    fx_close = market.fx_close.copy()
    fx_values = market.fx_values.copy()
    fx_close[future] = 1500
    fx_values[future] = 1500
    dividends = market.dividend.copy()
    future_pos = int(market.closes.searchsorted(kst_closes(pd.DatetimeIndex(["2025-01-02"]))[0]))
    dividends[future_pos, 0] = 0.1
    altered = replace(baseline, fx_close=fx_close, fx_values=fx_values, dividend=dividends, payment={
        **payment, (future_pos, 0): kst_closes(pd.DatetimeIndex(["2025-01-15"]))[0],
    })
    plan = NativePlan("2024-12-01", "2025-01-01")
    # When
    a = run_native_dca(baseline, plan, policy_factory=lambda: lambda s: NativeDecision({"A": 1}))
    b = run_native_dca(altered, plan, policy_factory=lambda: lambda s: NativeDecision({"A": 1}))
    # Then: only paid-year totals are visible; pending amounts are USD only.
    assert a.decisions == b.decisions
    snap = a.decisions[1].snapshot
    assert snap.gross_dividends_by_year_krw == {}
    assert snap.receivable_usd["A"] > 0
    assert a.gross_dividends_krw != b.gross_dividends_krw


def test_weekly_decisions_do_not_create_weekly_contributions() -> None:
    # Given: weekly Wednesdays, independent of first-weekday monthly funding.
    market = decision_market()
    dates = tuple(pd.date_range("2024-12-04 09:00", "2025-01-29 09:00", freq="W-WED", tz="Asia/Seoul"))
    plan = NativePlan("2024-12-01", "2025-01-01", decision_dates=dates)
    # When
    result = run_native_dca(market, plan, policy_factory=lambda: lambda s: NativeDecision({"A": 1}))
    # Then
    assert tuple(audit.snapshot.at_kst for audit in result.decisions) == dates
    assert result.contributions == 2 and result.paid_krw == 1_000_000
    assert result.decisions[0].snapshot.contribution_krw == 0
    january = next(a.snapshot for a in result.decisions if a.snapshot.at_kst.month == 1)
    assert january.contribution_krw == 500_000
    assert january.total_contributed_krw == 1_000_000
    assert result.daily_cash.iloc[0]["spendable_krw"] == 500_000


def test_pending_sale_snapshot_does_not_spend_or_tax_future_settlement() -> None:
    # Given: daily explicit decisions straddle a taxable sale and its settlement.
    market = decision_market()
    price = market.price.copy()
    price[market.closes >= kst_closes(pd.DatetimeIndex(["2024-12-03"]))[0]] = 2
    market = replace(market, price=price)
    dates = tuple(pd.Timestamp(day, tz="Asia/Seoul") for day in (
        "2024-12-02 09:00", "2024-12-04 09:00", "2024-12-05 09:00", "2024-12-06 09:00",
    ))
    plan = NativePlan(
        "2024-12-01", "2024-12-01", decision_dates=dates, sell_band=0,
        transaction_cost=0, fx_spread=0, annual_gain_exemption_krw=0,
    )

    def policy(snapshot: NativeSnapshot) -> NativeDecision:
        return NativeDecision({"A": 1}) if snapshot.at_kst == dates[0] else NativeDecision({}, krw_weight=1)

    # When
    result = run_native_dca(market, plan, policy_factory=lambda: policy)
    # Then: Dec 5 funding-time snapshot precedes that day's US settlement close.
    unsettled = result.decisions[2].snapshot
    settled = result.decisions[3].snapshot
    assert unsettled.spendable_usd == unsettled.spendable_krw == 0
    assert unsettled.realized_gain_by_year_krw == {}
    assert any(event.kind == "sale" for event in unsettled.pending_events)
    assert settled.spendable_usd == pytest.approx(890)
    assert settled.tax_reserve_krw == pytest.approx(110_000)
    assert settled.realized_gain_by_year_krw == {2024: pytest.approx(500_000)}


@pytest.mark.parametrize("dates", [
    (pd.Timestamp("2024-12-04"),),
    (pd.Timestamp("2024-12-04 09:00", tz="Asia/Seoul"),
     pd.Timestamp("2024-12-04 10:00", tz="Asia/Seoul")),
    (pd.Timestamp("2024-12-05 09:00", tz="Asia/Seoul"),
     pd.Timestamp("2024-12-04 09:00", tz="Asia/Seoul")),
])
def test_invalid_decision_calendars_raise_typed_errors(dates: tuple[pd.Timestamp, ...]) -> None:
    # Given / When / Then
    with pytest.raises(NativeLedgerError, match="invalid_calendar"):
        _ = run_native_dca(
            decision_market(), NativePlan("2024-12-01", "2025-01-01", decision_dates=dates),
            policy_factory=lambda: lambda s: NativeDecision({"A": 1}),
        )
