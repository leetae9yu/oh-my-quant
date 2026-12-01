from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.engine.native_decisions import (
    NativeAction, NativeBuyOnly, NativeDecision, NativeHold, NativeObservation,
    NativePlan, NativePolicy, NativeSnapshot,
)
from omq.engine.native_ledger import run_native_dca
from tests.test_native_ledger import market_fixture


class ObservingPolicy:
    """Per-run accumulator exercising the optional observer capability."""

    def __init__(self) -> None:
        self.observations: list[NativeObservation] = []
        self.states: list[tuple[pd.Timestamp, float, float, float]] = []
        self.wealth: float = 1.0
        self.high: float = 1.0
        self.integral: float = 0.0

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        self.states.append((snapshot.at_kst, self.wealth, self.high, self.integral))
        if self.observations:
            assert self.observations[-1].at_kst == snapshot.prior_close_at_kst
        return NativeDecision({"A": 1})

    def observe_close(self, observation: NativeObservation) -> None:
        if self.observations:
            self.wealth *= (
                observation.nav_krw - observation.external_flow_krw
            ) / self.observations[-1].nav_krw
        self.high = max(self.high, self.wealth)
        self.integral = 0.98 * self.integral + 0.02 * (1 - self.wealth / self.high)
        self.observations.append(observation)


def test_observer_is_causal_fresh_and_cannot_add_orders() -> None:
    # Given: a loss before a cadence decision and a future price/FX perturbation.
    market = market_fixture((("2025-02-10", "A", -0.2),))
    dates = tuple(pd.Timestamp(d, tz="Asia/Seoul") for d in (
        "2025-02-03 09:00", "2025-02-17 09:00",
    ))
    plan = NativePlan("2025-02", "2025-02", decision_dates=dates, transaction_cost=0, fx_spread=0)
    future = market.closes > dates[-1]
    prices, fx, fx_values = market.price.copy(), market.fx_close.copy(), market.fx_values.copy()
    prices[future] *= 2
    fx[future] *= 2
    fx_values[future] *= 2
    instances: list[ObservingPolicy] = []

    def factory() -> NativePolicy:
        policy = ObservingPolicy()
        instances.append(policy)
        return policy

    # When
    base = run_native_dca(market, plan, policy_factory=factory)
    altered = run_native_dca(
        replace(market, price=prices, fx_close=fx, fx_values=fx_values),
        plan, policy_factory=factory,
    )
    # Then: after-close state is fresh, but future execution marks never leak.
    a, b = instances
    assert a is not b and a.states == b.states
    assert a.states[0][1:] == (1, 1, 0)
    assert a.states[-1][1] == pytest.approx(0.8)
    assert a.states[-1][3] > 0
    assert [o for o in a.observations if o.at_kst < dates[-1]] == [
        o for o in b.observations if o.at_kst < dates[-1]
    ]
    assert len(a.observations) == len(base.daily_nav_krw)
    np.testing.assert_allclose([o.nav_krw for o in a.observations], base.daily_nav_krw)
    assert len(base.decisions) == len(altered.decisions) == 2
    assert len([e for e in base.executions if e.kind == "buy"]) == 1


def test_observer_unitization_removes_literal_monthly_funding() -> None:
    # Given: flat marks, two deposits, one independently constructed policy.
    policy = ObservingPolicy()
    plan = NativePlan("2025-02", "2025-03", transaction_cost=0, fx_spread=0)
    # When
    result = run_native_dca(market_fixture(), plan, policy_factory=lambda: policy)
    # Then: doubling paid-in capital is neither return nor a new high.
    assert policy.wealth == policy.high == 1
    assert policy.integral == 0
    assert sum(o.external_flow_krw for o in policy.observations) == result.paid_krw == 1_000_000
    assert [o.external_flow_krw for o in policy.observations if o.external_flow_krw] == [
        500_000, 500_000,
    ]


def test_hold_preserves_settlement_intent_and_does_not_convert_funding() -> None:
    # Given: A->B rotation followed by hold before proceeds become spendable.
    market = market_fixture()
    dates = tuple(pd.Timestamp(d, tz="Asia/Seoul") for d in (
        "2025-02-03 09:00", "2025-02-10 09:00", "2025-02-12 09:00", "2025-03-03 09:00",
    ))
    plan = NativePlan("2025-02", "2025-03", decision_dates=dates, sell_band=0,
                      transaction_cost=0, fx_spread=0)

    def policy(snapshot: NativeSnapshot) -> NativeAction:
        if snapshot.at_kst == dates[0]:
            return NativeDecision({"A": 1})
        if snapshot.at_kst == dates[1]:
            return NativeDecision({"B": 1})
        return NativeHold()

    # When
    result = run_native_dca(market, plan, policy_factory=lambda: policy)
    # Then: holding neither cancels the B purchase nor authorizes March FX.
    buys = [e for e in result.executions if e.kind == "buy"]
    assert [e.ticker for e in buys] == ["A", "B"]
    assert buys[1].at_kst > dates[2]
    assert len([e for e in result.executions if e.kind == "krw_to_usd"]) == 1
    assert result.daily_cash.iloc[-1]["spendable_krw"] == 500_000


@pytest.mark.parametrize("mode", ["buy_underweight", "sell_rebalance"])
def test_hold_preserves_known_paid_dividend_instruction(mode: str) -> None:
    # Given: dividend pays before a decision, which explicitly chooses hold.
    market = market_fixture(dividends=(("2025-02-28", "2025-03-02", "A", 0.1),))
    plan = NativePlan("2025-02", "2025-03", transaction_cost=0, fx_spread=0)
    if mode == "buy_underweight":
        plan = replace(plan, rebalance="buy_underweight")

    def policy(snapshot: NativeSnapshot) -> NativeAction:
        return NativeDecision({"A": 1}) if snapshot.total_contributed_krw == 500_000 else NativeHold()

    # When
    result = run_native_dca(market, plan, policy_factory=lambda: policy)
    # Then: known paid cash executes its standing DRIP exactly once.
    assert [e.amount_usd for e in result.executions if e.kind == "buy"] == [500, 42.5]
    assert result.daily_cash.iloc[-1]["spendable_krw"] == 500_000


@pytest.mark.parametrize("cap", [0.0, 100_000.0, 500_000.0])
def test_buy_only_caps_contribution_and_preserves_unused_cash(cap: float) -> None:
    # Given: a contribution held until a non-funding decision.
    dates = tuple(pd.Timestamp(d, tz="Asia/Seoul") for d in (
        "2025-02-03 09:00", "2025-02-10 09:00",
    ))
    plan = NativePlan("2025-02", "2025-02", decision_dates=dates, transaction_cost=0.003,
                      fx_spread=0.005, sell_band=0)

    def policy(snapshot: NativeSnapshot) -> NativeAction:
        if snapshot.at_kst == dates[0]:
            return NativeHold()
        assert snapshot.contribution_krw == 0 and snapshot.spendable_krw == 500_000
        return NativeBuyOnly({"A": 0.2}, cap, {"A": 0.21})

    # When
    result = run_native_dca(market_fixture(), plan, policy_factory=lambda: policy)
    # Then: the fee-inclusive cash cap and known upper cap both bind.
    converted = sum(e.amount_krw for e in result.executions if e.kind == "krw_to_usd")
    assert converted == pytest.approx(min(cap, 105_525))
    buys = [e for e in result.executions if e.kind == "buy"]
    assert sum(e.amount_usd for e in buys) <= 105 + 1e-10
    assert all(e.at_kst > dates[1] for e in buys)
    assert not [e for e in result.executions if e.kind == "sell" and e.at_kst < result.liquidation_at_kst]
    fees = sum(e.fee_krw + e.fee_usd * 1000 for e in result.executions)
    assert result.terminal_krw + fees == pytest.approx(500_000)


def test_buy_only_does_not_replace_prior_settlement_target() -> None:
    # Given: A is sold for B; an intervening capped C-free purchase cannot erase B.
    dates = tuple(pd.Timestamp(d, tz="Asia/Seoul") for d in (
        "2025-02-03 09:00", "2025-02-10 09:00", "2025-02-11 09:00",
    ))
    actions: tuple[NativeAction, ...] = (
        NativeDecision({"A": 1}), NativeDecision({"B": 1}),
        NativeBuyOnly({"A": 1}, 0, {"A": 1}),
    )
    plan = NativePlan("2025-02", "2025-02", decision_dates=dates, transaction_cost=0,
                      fx_spread=0, sell_band=0)
    # When
    result = run_native_dca(
        market_fixture(), plan,
        policy_factory=lambda: lambda snapshot: actions[dates.index(snapshot.at_kst)],
    )
    # Then
    assert [e.ticker for e in result.executions if e.kind == "buy"] == ["A", "B"]
