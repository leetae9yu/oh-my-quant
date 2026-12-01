"""Boundary and event-compression oracles on synthetic native books."""

from dataclasses import replace
from math import log

import numpy as np
import pandas as pd
import pytest

from omq.engine.native_accounting import Dividend, NativeBook
from omq.engine.native_decisions import NativeDecision, NativePlan
from omq.engine.native_ledger import run_native_dca
from omq.research.adaptive_execution import ExecutionModel, ExecutionPolicy
from omq.research.adaptive_execution_book import SaleBasisHistory
from omq.research.adaptive_execution_common import growth_covariance
from omq.research.adaptive_execution_fx import ExecutionPreparation, FXFit, forecast, prepare_execution_market
from omq.research.adaptive_execution_planner import action_at, frozen_market, plan_tracking
from omq.research.adaptive_execution_planner import weights as shadow_weights
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_types import ASSETS
from tests.test_adaptive_execution import bundle_fixture, dates, known_snapshot, policy_plan


def test_p22_currency_split_does_not_invent_negative_usd_cash() -> None:
    current = np.zeros(len(ASSETS) + 2)
    current[ASSETS.index("QQQ")], current[-2] = .8, .2
    action = action_at(0, current, current)
    assert action.usd_weight == 0
    assert action.krw_weight == .2
    assert sum(action.security_weights.values()) + action.krw_weight + action.usd_weight == pytest.approx(1)


def test_p22_roundoff_correction_never_hides_material_negative_cash() -> None:
    current = np.zeros(len(ASSETS) + 2)
    current[ASSETS.index("QQQ")], current[-2], current[-1] = .9, .11, -.01
    with pytest.raises(AdaptiveNumericalError, match="capital"):
        _ = action_at(0, current, current)


def test_p22_earned_dollar_dividend_has_currency_risk_not_stock_risk() -> None:
    book = NativeBook.empty(len(ASSETS))
    book.receivable[ASSETS.index("GLD")] = 100
    exposure = shadow_weights(book, np.full(len(ASSETS), 100.0), 1000.0)
    assert exposure[ASSETS.index("GLD")] == 0
    assert exposure[-1] == 1
    assert exposure.sum() == 1


@pytest.mark.parametrize("fractional", [True, False])
@pytest.mark.parametrize("offset", [1, 5, 22])
@pytest.mark.parametrize("stage_payment", [False, True])
def test_p22_compression_matches_stepwise_all_sequences_and_pending_events(
    fractional: bool, offset: int, stage_payment: bool,
) -> None:
    bundle = bundle_fixture()
    at = dates("2024-02-28")[0]
    start = int(bundle.native.closes.searchsorted(at, side="right"))
    next_at = bundle.native.closes[start + offset - 1].normalize() + pd.Timedelta(hours=9)
    plan = replace(
        policy_plan("P22"), decision_dates=(at, next_at),
        fractional_shares=fractional, min_trade_usd=10, transaction_cost=0.003,
        annual_gain_exemption_krw=1000,
    )
    book = NativeBook.empty(len(ASSETS))
    book.usd, book.krw = 120.0, 90_000
    book.shares[ASSETS.index("GLD")] = 2
    book.basis[ASSETS.index("GLD")] = 100_000
    allocation = np.zeros(len(ASSETS))
    allocation[ASSETS.index("QQQ")] = 110
    book.buy(allocation, bundle.native, plan, start - 1)
    sell = np.zeros(len(ASSETS))
    sell[ASSETS.index("GLD")] = 1
    book.sell(sell, bundle.native, plan, start - 1)
    payment = start + offset if stage_payment else start + 3
    dividend = Dividend(ASSETS.index("GLD"), bundle.native.closes[start - 1],
                        bundle.native.closes[payment], 10, 8.5)
    book.dividends.append(dividend)
    book.receivable[ASSETS.index("GLD")] += dividend.net_usd
    snapshot = known_snapshot(bundle, plan, at, book)
    covariance = growth_covariance(bundle, start - 1)
    assert covariance is not None
    before = (book.krw, book.usd, book.shares.copy(), book.basis.copy())
    fast = plan_tracking(bundle, plan, snapshot, covariance, SaleBasisHistory(), False)
    daily = plan_tracking(bundle, plan, snapshot, covariance, SaleBasisHistory(), False, compressed=False)
    assert fast[:2] == daily[:2]
    assert [sequence for sequence, _ in fast[2]] == [sequence for sequence, _ in daily[2]]
    np.testing.assert_allclose([score for _, score in fast[2]], [score for _, score in daily[2]],
                               rtol=1e-13, atol=1e-14)
    assert len(fast[2]) == (16 if offset < 21 else 4)
    # NativeBook planning never mutates the real account or its pending events.
    assert (book.krw, book.usd) == before[:2]
    np.testing.assert_equal(book.shares, before[2])
    np.testing.assert_equal(book.basis, before[3])


@pytest.mark.parametrize("model", ["P21", "P22", "P23", "P24"])
def test_actual_whole_share_minimum_order_execution(model: ExecutionModel) -> None:
    bundle = bundle_fixture()
    # Tracking risk must exceed trading costs so the planner actually invests;
    # this fixture is about order granularity, not the optimal cash decision.
    bundle = replace(bundle, learning_usd=bundle.learning_usd * 30,
                     learning_krw=bundle.learning_krw * 30)
    plan = replace(policy_plan(model), fractional_shares=False, min_trade_usd=10,
                   transaction_cost=0.003)
    policy = ExecutionPolicy(model, bundle, plan, False)
    result = run_native_dca(bundle.native, plan, policy_factory=lambda: policy)
    buys = [e for e in result.executions if e.kind == "buy"]
    assert buys
    assert all(e.shares == int(e.shares) for e in buys)
    assert all(e.amount_usd - e.fee_usd >= 10 for e in buys)
    assert result.daily_cash["spendable_usd"].min() >= 0


def test_p23_risk_cash_and_tax_reserve_are_not_conversion_tranches() -> None:
    bundle = bundle_fixture()
    plan = policy_plan("P23")
    assert plan.decision_dates is not None
    policy = ExecutionPolicy("P23", bundle, plan, False)
    policy.risk_krw = 100_000
    policy.contributions.seen = 1
    book = NativeBook.empty(len(ASSETS))
    book.krw = 600_000
    book.reserve = 50_000
    at = dates("2024-03-01")[0]
    snapshot = replace(known_snapshot(bundle, plan, at, book), total_contributed_krw=1_000_000)
    action = policy(snapshot)
    assert isinstance(action, NativeDecision)
    assert action.convert_krw_fraction == pytest.approx(500_000 / 600_000)
    assert policy.risk_krw == 100_000
    assert policy.contributions.remaining == 0


def test_p24_exact_31_session_lock_and_no_automatic_return() -> None:
    bundle = bundle_fixture()
    first = dates("2024-02-01")[0]
    switch = int(bundle.native.closes.searchsorted(first, side="right"))
    early = bundle.native.closes[switch + 30].normalize() + pd.Timedelta(hours=9)
    mature = bundle.native.closes[switch + 31].normalize() + pd.Timedelta(hours=9)
    late = bundle.native.closes[switch + 32].normalize() + pd.Timedelta(hours=9)
    plan = replace(policy_plan("P24"), decision_dates=(early, mature, late))
    policy = ExecutionPolicy("P24", bundle, plan, False)
    policy.gold, policy.switch_position = "IAU", switch
    book = NativeBook.empty(len(ASSETS))
    book.shares[ASSETS.index("IAU")] = 1
    book.basis[ASSETS.index("IAU")] = 100_000  # Not enough loss to beat switch costs.
    book.annual_gains[2024] = 3_000_000
    for at in (early, mature):
        action = policy(known_snapshot(bundle, plan, at, book))
        assert isinstance(action, NativeDecision) and action.security_weights["IAU"] == 0.2
    assert policy.audit[0].reason == "31-session substitution lock"
    assert policy.audit[1].reason != "31-session substitution lock"
    assert policy.gold == "IAU"
    book.basis[ASSETS.index("IAU")] = 200_000
    reverse = policy(known_snapshot(bundle, plan, late, book))
    assert isinstance(reverse, NativeDecision) and reverse.security_weights["GLD"] == 0.2
    assert policy.audit[-1].reason == "harvest finalized pooled loss"


def test_p24_postpones_unsettled_basis_and_next_year_sale() -> None:
    bundle = bundle_fixture()
    at = dates("2024-12-31")[0]
    plan = NativePlan("2024-12", "2024-12", sell_band=0, decision_dates=(at,))
    book = NativeBook.empty(len(ASSETS))
    book.shares[ASSETS.index("GLD")] = 1
    book.basis[ASSETS.index("GLD")] = 200_000
    book.annual_gains[2024] = 4_000_000
    policy = ExecutionPolicy("P24", bundle, plan, False)
    action = policy(known_snapshot(bundle, plan, at, book))
    assert isinstance(action, NativeDecision) and action.security_weights["GLD"] == 0.2
    assert policy.audit[-1].reason == "sale would settle in another tax year"
    february = policy_plan("P24")
    assert february.decision_dates is not None
    buy_at = int(bundle.native.closes.searchsorted(february.decision_dates[0])) - 1
    book.usd = 100
    allocation = np.zeros(len(ASSETS))
    allocation[ASSETS.index("GLD")] = 100
    book.buy(allocation, bundle.native, february, buy_at)
    policy = ExecutionPolicy("P24", bundle, february, False)
    _ = policy(known_snapshot(bundle, february, february.decision_dates[0], book))
    assert policy.audit[-1].reason == "gold purchase basis unsettled"


def test_p23_matures_missing_funding_callback_at_next_weekly_decision() -> None:
    bundle = bundle_fixture()
    plan = replace(policy_plan("P23"), decision_dates=dates("2024-02-05", "2024-03-11"))
    policy = ExecutionPolicy("P23", bundle, plan, False)
    initial = dates("2024-02-01")[0]
    fit = FXFit(initial - pd.Timedelta(days=40), initial - pd.Timedelta(days=39), 756,
                0.9, log(900) * 0.1, 0)
    policy.preparation = ExecutionPreparation(np.full(len(bundle.native.closes), log(1000)), (fit,))
    result = run_native_dca(bundle.native, plan, policy_factory=lambda: policy)
    assert policy.audit[0].tranche_ages[0][0] == initial
    assert policy.audit[1].tranche_ages[0][1] > 21
    assert policy.audit[1].tranche_ages[1][1] < 21
    converted = [e for e in result.executions if e.kind == "krw_to_usd"]
    assert len(converted) == 1 and converted[0].amount_krw == 500_000
    assert policy.contributions.remaining == 500_000


def test_p23_monthly_ols_and_gaussian_forecast_match_independent_recursion() -> None:
    bundle = bundle_fixture()
    log_fx = log(1000) + 0.03 * np.sin(np.arange(len(bundle.native.closes)) / 8)
    fx = np.exp(log_fx)
    bundle = replace(bundle, native=replace(bundle.native, fx_values=fx, fx_close=fx))
    prepared = prepare_execution_market(bundle)
    fit = prepared.fits[-1]
    observed = prepared.log_fx[bundle.native.closes < fit.fit_at_kst]
    observed = observed[np.isfinite(observed)][-756:]
    slope = np.polyfit(observed[:-1], observed[1:], 1)[0]
    phi = float(np.clip(slope, 0, 0.995))
    intercept = float(np.mean(observed[1:] - phi * observed[:-1]))
    residual = observed[1:] - phi * observed[:-1] - intercept
    assert fit.observations == 756
    assert fit.phi == pytest.approx(phi)
    assert fit.intercept == pytest.approx(intercept)
    assert fit.variance == pytest.approx(float(np.var(residual)))
    index = int(bundle.native.closes.searchsorted(fit.active_at_kst))
    x = prepared.log_fx.item(index)
    mean, variance = x, 0.0
    for _ in range(21):
        mean = fit.intercept + fit.phi * mean
        variance = fit.variance + fit.phi ** 2 * variance
    prediction = forecast(prepared, bundle, index)
    assert prediction is not None
    assert prediction[1] == pytest.approx(float(np.exp(mean - x + 0.5 * variance) - 1))


def test_p22_source_tail_keeps_all_21_sessions_without_future_marks() -> None:
    bundle = bundle_fixture()
    # A synthetic source ending just after an allowed final-month decision.
    at = dates("2025-04-28")[0]
    plan = NativePlan("2025-04", "2025-04", sell_band=0, decision_dates=(at,))
    book = NativeBook.empty(len(ASSETS))
    book.krw = 500_000
    snapshot = known_snapshot(bundle, plan, at, book)
    market = frozen_market(bundle, snapshot)
    start = int(market.closes.searchsorted(at, side="right"))
    assert len(market.closes) >= start + 23
    assert market.closes[-1] > bundle.native.closes[-1]
    assert np.all(market.price[start:start + 21] == 100)
    assert np.all(market.fx_close[start:start + 21] == 1000)
    covariance = growth_covariance(bundle, start - 1)
    assert covariance is not None
    chosen = plan_tracking(bundle, plan, snapshot, covariance, SaleBasisHistory(), True)
    daily = plan_tracking(bundle, plan, snapshot, covariance, SaleBasisHistory(), True, compressed=False)
    np.testing.assert_allclose([score for _, score in chosen[2]], [score for _, score in daily[2]],
                               rtol=1e-13, atol=1e-14)
    # Cash-hold sequence has no costs and exactly21 equal daily loss terms.
    g = np.array([0.6, 0.2, 0.2])
    assert dict(chosen[2])[(0,)] == pytest.approx(21 * 2 * float(g @ covariance @ g))
