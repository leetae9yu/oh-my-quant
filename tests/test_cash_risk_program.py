from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.native_decisions import NativePlan, NativeSnapshot
from omq.engine.native_ledger import run_native_dca
from omq.engine.portfolio_dca import make_market
from omq.research.cash_risk_inputs import CashForecast, FxRule, joint_currency_scenarios
from omq.research.risk_program_inputs import ASSETS
from omq.strategies.cash_risk_optimization import cash_es_target, desired_cash_target
from omq.strategies.cash_risk_policies import CurrencyTiming, StateAwarePolicy
from omq.strategies.cash_state_costs import incremental_tax, projected_interim


def snapshot() -> NativeSnapshot:
    at = pd.Timestamp("2025-01-01 09:00", tz="Asia/Seoul")
    zero: dict[str, float] = dict.fromkeys(ASSETS, 0.0)
    return NativeSnapshot(
        at, at - pd.Timedelta(days=1), at - pd.Timedelta(days=2), 1000, 1000,
        0, 10_000_000, dict.fromkeys(ASSETS, 100.0), {**zero, "SPY": 100},
        {**zero, "SPY": 5_000_000}, zero, zero, {**zero, "SPY": 1.0},
        0, 0, 0, 0, 0, 10_000_000, {2025: 4_000_000}, {}, {}, (),
    )


def test_c3_permutation_preserves_raw_marginals_and_is_deterministic() -> None:
    # Given
    rng = np.random.default_rng(17)
    usd, fx = rng.normal(0, 0.05, (120, 4)), rng.normal(0, 0.03, 120)
    # When
    joint, independent = joint_currency_scenarios(usd, fx, "2025-01")
    reconstructed = (1 + independent[:, 0]) / (1 + usd[:, 0]) - 1
    # Then
    np.testing.assert_allclose(np.sort(reconstructed), np.sort(fx), atol=1e-15)
    np.testing.assert_allclose(joint, (1 + usd) * (1 + fx[:, None]) - 1)
    np.testing.assert_array_equal(independent, joint_currency_scenarios(usd, fx, "2025-01")[1])
    assert not np.allclose(independent, joint)


def test_cash_optimizers_obey_constraints_without_leverage() -> None:
    # Given
    mean = np.array([0.02, 0.01, 0.001, 0.0001, 0.0, 0.0])
    covariance = np.diag([0.01, 0.01, 0.01, 0.0001, 0, 0.001])
    scenarios = np.vstack((np.full((6, 4), -0.1), np.full((114, 4), 0.01)))
    # When
    variance_weights = desired_cash_target(mean, covariance, 0.03)
    es_weights = cash_es_target(mean[:5], np.c_[scenarios, np.zeros(120)], 0.03)
    # Then
    assert variance_weights.sum() == pytest.approx(1)
    assert variance_weights @ covariance @ variance_weights <= 0.03**2 + 1e-7
    assert es_weights.sum() == pytest.approx(1)
    assert es_weights[:4].sum() <= 0.3 + 1e-7
    assert es_weights.min() >= -1e-8


def test_pending_sale_proceeds_cannot_finance_interim_purchases() -> None:
    # Given: swap SPY into QQQ with no spendable cash, zero sell band.
    state = snapshot()
    target = np.array([0., 1., 0., 0., 0., 0.])
    plan = NativePlan("2025-01", "2025-01", sell_band=0, transaction_cost=0, fx_spread=0)
    # When
    exposure, sells, buys, cost = projected_interim(state, target, plan)
    # Then: sold proceeds are USD exposure but cannot buy QQQ yet.
    np.testing.assert_array_equal(sells, [1, 0, 0, 0])
    np.testing.assert_array_equal(buys, [0, 0, 0, 0])
    np.testing.assert_array_equal(exposure, [0, 0, 0, 0, 0, 1])
    assert cost == 0


def test_january_tax_cost_uses_new_year_and_known_pooled_basis() -> None:
    # Given: KST January 1 is still December 31 in New York.
    state = snapshot()
    plan = NativePlan("2025-01", "2025-01", transaction_cost=0)
    # When
    cost = incremental_tax(state, np.array([0.5, 0, 0, 0]), plan)
    # Then: the 2025 exemption is already used; half the position realizes 2.5m.
    assert cost == pytest.approx(0.22 * 2_500_000 / 10_000_000)
    assert incremental_tax(state, np.zeros(4), plan) == 0


def test_d3_can_reject_safe_terminal_cash_due_to_interim_fx_risk() -> None:
    # Given: SPY is low KRW risk; selling it first leaves high-risk pending USD.
    state = snapshot()
    cash = np.array([0., 0., 0., 0., 1., 0.])
    forecast = CashForecast(
        "2025-01", state.at_kst, np.array([-0.1, 0, 0, 0, 0, 0]),
        np.diag([0.0004, 0.01, 0.01, 0.01, 0, 0.04]), 0.03, cash, cash, cash,
    )
    plan = NativePlan("2025-01", "2025-01", transaction_cost=0, fx_spread=0, capital_gains_rate=0)
    # When
    d2 = StateAwarePolicy("D2_tax", {"2025-01": forecast}, plan)(state)
    d3 = StateAwarePolicy("D3_settlement", {"2025-01": forecast}, plan)(state)
    # Then
    assert d2.krw_weight == 1
    assert d3.security_weights["SPY"] == 1


def test_c2_retains_original_deposits_as_cash_and_reuses_the_remainder() -> None:
    # Given: fixed prices/FX, half of available KRW converted at each decision.
    closes = kst_closes(pd.bdate_range("2024-12-20", "2025-03-07"))
    returns = pd.DataFrame(0.0, index=closes, columns=list(ASSETS))
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    rule = FxRule(0, 0.5, {"2025-01": 1, "2025-02": 1}, {})
    plan = NativePlan("2025-01", "2025-02", rebalance="buy_underweight", transaction_cost=0, fx_spread=0)
    # When
    result = run_native_dca(market, plan, policy_factory=lambda: CurrencyTiming(rule, True))
    # Then: 250k retained plus the original second 500k deposit.
    assert result.decisions[1].snapshot.spendable_krw == pytest.approx(750_000)
    assert result.terminal_krw == pytest.approx(1_000_000)
    assert not any(event.kind == "sell" and event.at_kst < closes[-6] for event in result.executions)


def test_d2_equals_d1_when_capital_gains_tax_is_zero() -> None:
    # Given
    state = snapshot()
    cash = np.array([0., 0., 0., 0., 1., 0.])
    forecast = CashForecast(
        "2025-01", state.at_kst, np.zeros(6), np.eye(6) * 0.0001, 0.03,
        cash, cash, cash,
    )
    plan = NativePlan("2025-01", "2025-01", capital_gains_rate=0)
    # When / Then
    assert StateAwarePolicy("D1_inventory", {"2025-01": forecast}, plan)(state) == StateAwarePolicy(
        "D2_tax", {"2025-01": forecast}, plan,
    )(replace(state, basis_finalized_krw=dict.fromkeys(ASSETS, 0.0)))
