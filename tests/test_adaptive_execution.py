"""Deterministic native-account contract tests; no actual-data model backtests."""

from dataclasses import replace
from math import log

import numpy as np
import pandas as pd
import pytest

from omq.engine.native_accounting import NativeBook
from omq.engine.native_decisions import NativeBuyOnly, NativeDecision, NativeHold, NativePlan, NativeSnapshot
from omq.engine.native_ledger import _snapshot, run_native_dca
from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_execution import ExecutionModel, ExecutionPolicy, make_execution_policy
from omq.research.adaptive_execution_book import SaleBasisHistory, shadow_book
from omq.research.adaptive_execution_box import minimum_l1_box
from omq.research.adaptive_execution_fx import ExecutionPreparation, FXFit, forecast, prepare_execution_market
from omq.research.adaptive_execution_planner import frozen_market
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle


def bundle_fixture() -> AdaptiveMarketBundle:
    days = pd.bdate_range("2021-01-01", "2025-04-30") + pd.Timedelta(hours=16)
    closes = days.tz_localize("America/New_York").tz_convert("Asia/Seoul")
    length = len(closes)
    phase = np.arange(length)[:, None]
    returns = 0.001 * np.sin(phase / 11 + np.arange(len(ASSETS))[None, :]) + 0.0001
    returns[:, ASSETS.index("IAU")] = returns[:, ASSETS.index("GLD")] + 0.00001 * np.cos(phase[:, 0])
    price = np.full_like(returns, 100)
    fx = np.full(length, 1000.0)
    native = PortfolioMarket(
        closes, ASSETS, price, np.zeros_like(price), {},
        closes.to_numpy("datetime64[ns]").astype(np.int64), fx, fx,
    )
    return AdaptiveMarketBundle(
        native, np.ones_like(price), returns, returns.copy(),
        np.ones_like(price, dtype=np.bool_), np.zeros_like(price, dtype=np.bool_), (), (),
    )


def dates(*days: str) -> tuple[pd.Timestamp, ...]:
    return tuple(pd.Timestamp(day + " 09:00", tz="Asia/Seoul") for day in days)


def policy_plan(model: ExecutionModel, *, annual_gain_exemption_krw: float = 2_500_000) -> NativePlan:
    return NativePlan(
        "2024-02", "2024-03", sell_band=0,
        rebalance="buy_underweight" if model == "P23" else "sell_rebalance",
        decision_dates=dates("2024-02-01", "2024-02-05", "2024-02-12", "2024-03-01", "2024-03-11"),
        annual_gain_exemption_krw=annual_gain_exemption_krw,
    )


def known_snapshot(
    bundle: AdaptiveMarketBundle, plan: NativePlan, at: pd.Timestamp, book: NativeBook,
) -> NativeSnapshot:
    buy = int(bundle.native.closes.searchsorted(at, side="right"))
    return _snapshot(book, bundle.native, plan, at, buy, 1, plan.monthly_krw)


@pytest.mark.parametrize("model", ["P21", "P22", "P23", "P24"])
@pytest.mark.parametrize("control", [False, True])
def test_all_pairs_run_native_fresh_and_only_on_cadence(model: ExecutionModel, control: bool) -> None:
    bundle = bundle_fixture()
    plan = policy_plan(model)
    first = make_execution_policy(model, bundle, plan, control=control)
    second = make_execution_policy(model, bundle, plan, control=control)
    assert isinstance(first, ExecutionPolicy) and isinstance(second, ExecutionPolicy)
    result = run_native_dca(bundle.native, plan, policy_factory=lambda: first,
                            share_multipliers=bundle.share_multipliers)
    assert first is not second and not second.audit and not second.contributions.tranches
    assert len(first.audit) == len(result.decisions) == len(plan.decision_dates or ())
    assert result.paid_krw == 1_000_000
    assert all(a.ready for a in first.audit)
    off = replace(result.decisions[0].snapshot, at_kst=dates("2024-02-02")[0])
    assert isinstance(first(off), NativeHold)
    assert len(first.audit) == len(result.decisions)
    again = run_native_dca(bundle.native, plan, policy_factory=lambda: second)
    np.testing.assert_allclose(result.daily_nav_krw, again.daily_nav_krw)
    assert first.audit == second.audit
    assert (result.daily_cash["spendable_krw"] >= -1e-6).all()
    assert (result.daily_cash["spendable_usd"] >= -1e-8).all()


@pytest.mark.parametrize("model", ["P21", "P22", "P23", "P24"])
def test_treatment_control_share_exact_cf_warmup(model: ExecutionModel) -> None:
    bundle = bundle_fixture()
    plan = replace(policy_plan(model), first_month="2021-02", last_month="2021-02",
                   decision_dates=dates("2021-02-01", "2021-02-08"))
    pairs = [ExecutionPolicy(model, bundle, plan, control) for control in (False, True)]
    outcomes = [run_native_dca(bundle.native, plan, policy_factory=lambda p=p: p) for p in pairs]
    for policy in pairs:
        assert all(not a.ready for a in policy.audit)
        assert all(a.action == NativeDecision({"SPY": 0.8}, krw_weight=0.2) for a in policy.audit)
    np.testing.assert_allclose(outcomes[0].daily_nav_krw, outcomes[1].daily_nav_krw)


def test_p21_exact_l1_face_covariance_tie_break_and_not_anchor() -> None:
    g = np.array([0.6, 0.2, 0.2])
    v = np.array([0.8, 0.1, 0.1, 0])
    h = np.array([0.05, 0.05, 0.05])
    covariance = np.diag([1.0, 4.0, 1.0])
    q = minimum_l1_box(v, g, covariance, h)
    # QQQ must reach .65; every split of the remaining .35 between the lower
    # bounds minimizes L1=.30. The true quadratic minimizer is .19/.16.
    np.testing.assert_allclose(q, [0.65, 0.19, 0.16, 0], atol=1e-8)
    assert np.abs(q - v).sum() == pytest.approx(0.3)
    assert not np.allclose(q[:3], g)


def test_p21_unused_contribution_survives_nonfunding_opportunity() -> None:
    bundle = bundle_fixture()
    plan = policy_plan("P21")
    assert plan.decision_dates is not None
    policy = ExecutionPolicy("P21", bundle, plan, False)
    book = NativeBook.empty(len(ASSETS))
    book.krw = 4000
    for ticker, value in (("QQQ", 0.6), ("GLD", 0.2), ("BIL", 0.2)):
        book.shares[ASSETS.index(ticker)] = value * 496000 / 100000
    first = known_snapshot(bundle, plan, plan.decision_dates[0], book)
    action = policy(first)
    assert isinstance(action, NativeBuyOnly) and action.max_buy_krw == 4000
    later = replace(first, at_kst=plan.decision_dates[1], contribution_krw=0,
                    prior_close_at_kst=bundle.native.closes[int(bundle.native.closes.searchsorted(plan.decision_dates[1])) - 1])
    again = policy(later)
    assert isinstance(again, NativeBuyOnly) and again.max_buy_krw == 4000
    assert set(again.security_weights) == {"QQQ", "GLD", "BIL"}


def test_p22_pending_provisional_basis_reconstruction_and_frozen_fx() -> None:
    bundle = bundle_fixture()
    plan = replace(policy_plan("P22"), decision_dates=dates("2024-02-01", "2024-02-02", "2024-02-05"))
    assert plan.decision_dates is not None
    book = NativeBook.empty(len(ASSETS))
    book.usd = 500
    first = int(bundle.native.closes.searchsorted(plan.decision_dates[0], side="right"))
    allocation = np.zeros(len(ASSETS))
    allocation[ASSETS.index("QQQ")] = 500
    book.buy(allocation, bundle.native, plan, first)
    before = known_snapshot(bundle, plan, plan.decision_dates[1], book)
    history = SaleBasisHistory()
    history.remember(bundle, before)
    second = int(bundle.native.closes.searchsorted(before.at_kst, side="right"))
    _ = book.advance(bundle.native, plan, bundle.native.closes[second])
    book.sell(book.shares * 0.5, bundle.native, plan, second)
    pending = known_snapshot(bundle, plan, plan.decision_dates[2], book)
    restored = shadow_book(pending, bundle, history, plan)
    assert len(restored.sales) == 1
    assert restored.sales[0].provisional_basis
    assert restored.sales[0].provisional_basis[0].usd == pytest.approx(250)
    frozen = frozen_market(bundle, pending)
    until = restored.sales[0].settle + pd.Timedelta(nanoseconds=1)
    _ = restored.advance(frozen, plan, until)
    assert restored.annual_gains == pytest.approx({2024: -499.500499500527})
    assert restored.usd > 0
    assert not restored.sales


def test_p22_planner_has_actual_cadence_stages_and_executes_first_only() -> None:
    bundle = bundle_fixture()
    plan = policy_plan("P22")
    treatment = ExecutionPolicy("P22", bundle, plan, False)
    control = ExecutionPolicy("P22", bundle, plan, True)
    result = run_native_dca(bundle.native, plan, policy_factory=lambda: treatment)
    _ = run_native_dca(bundle.native, plan, policy_factory=lambda: control)
    assert len(treatment.audit[0].planner_scores) == 16
    assert len(control.audit[0].planner_scores) == 4
    assert len(treatment.audit[0].planner_sequence) == 2
    assert len(control.audit[0].planner_sequence) == 1
    assert [d.decision for d in result.decisions] == [a.action for a in treatment.audit]
    monthly = replace(plan, decision_dates=None)
    policy = ExecutionPolicy("P22", bundle, monthly, False)
    _ = run_native_dca(bundle.native, monthly, policy_factory=lambda: policy)
    # February has 21 planning sessions: March funding lies outside its horizon.
    assert len(policy.audit[0].planner_scores) == 4


def test_p23_fit_activation_cache_and_usd_opportunity() -> None:
    bundle = bundle_fixture()
    preparation = prepare_execution_market(bundle)
    assert prepare_execution_market(bundle) is preparation
    fit = preparation.fits[0]
    active = int(bundle.native.closes.searchsorted(fit.active_at_kst))
    assert forecast(preparation, bundle, active - 1) is None
    result = forecast(preparation, bundle, active)
    assert result is not None and result[0] == fit
    usd = bundle.learning_usd[active - 251:active + 1, [ASSETS.index(t) for t in ("QQQ", "GLD", "BIL")]]
    assert result[2] == pytest.approx(max(0.0, float(np.array([0.6, 0.2, 0.2]) @ (10.5 * usd.mean(axis=0)))))
    assert fit.active_at_kst > fit.fit_at_kst
    assert bundle.native.closes[active - 1] < fit.fit_at_kst


def test_p23_exact_tranche_maturity_and_no_forecast_sales() -> None:
    bundle = bundle_fixture()
    initial = dates("2024-02-01")[0]
    deposit_position = int(bundle.native.closes.searchsorted(initial, side="right"))
    closes = bundle.native.closes
    # Twenty completed sessions are too young; twenty-one compel conversion.
    early = closes[deposit_position + 19].normalize() + pd.Timedelta(hours=9)
    mature = closes[deposit_position + 20].normalize() + pd.Timedelta(hours=9)
    plan = replace(policy_plan("P23"), decision_dates=(initial, early, mature))
    policy = ExecutionPolicy("P23", bundle, plan, False)
    fit = FXFit(initial - pd.Timedelta(days=40), initial - pd.Timedelta(days=39), 756, 0.9, log(900) * 0.1, 0)
    levels = np.full(len(closes), log(1000))
    policy.preparation = ExecutionPreparation(levels, (fit,))
    result = run_native_dca(bundle.native, plan, policy_factory=lambda: policy)
    assert [a.tranche_ages[0][1] for a in policy.audit] == [0, 20, 21]
    # March's new deposit is age zero on the February tranche's maturity date.
    assert [a.action.convert_krw_fraction for a in policy.audit if isinstance(a.action, NativeDecision)] == [0, 0, 0.5]
    conversions = [e for e in result.executions if e.kind == "krw_to_usd"]
    assert len(conversions) == 1 and conversions[0].at_kst == mature
    assert not [e for e in result.executions if e.kind == "sell" and e.at_kst < result.liquidation_at_kst]
    assert [e.at_kst for e in result.executions if e.kind == "funding"][0] == initial
    assert policy.contributions.remaining == 500_000
    assert policy.contributions.tranches[0].at_kst == dates("2024-03-01")[0]


def test_p24_actual_tax_loss_sale_settles_before_substitute_buy() -> None:
    bundle = bundle_fixture()
    dates_ = dates("2024-02-01", "2024-02-12", "2024-02-19", "2024-02-26", "2024-03-11", "2024-03-18")
    prices = bundle.native.price.copy()
    prices[bundle.native.closes > dates("2024-02-05")[0], ASSETS.index("QQQ")] = 200
    prices[bundle.native.closes > dates("2024-02-13")[0], ASSETS.index("GLD")] = 50
    bundle = replace(bundle, native=replace(bundle.native, price=prices))
    plan = replace(policy_plan("P24", annual_gain_exemption_krw=1000), decision_dates=dates_)
    policy = ExecutionPolicy("P24", bundle, plan, False)
    result = run_native_dca(bundle.native, plan, policy_factory=lambda: policy)
    harvests = [a for a in policy.audit if a.reason == "harvest finalized pooled loss"]
    assert len(harvests) == 1
    sales = [e for e in result.executions if e.kind == "sell" and e.ticker == "GLD" and e.at_kst > harvests[0].at_kst]
    buys = [e for e in result.executions if e.kind == "buy" and e.ticker == "IAU"]
    assert sales and buys and sales[0].due_at_kst is not None
    # The new March deposit is already spendable: any immediate purchase is
    # funded from it, while the harvested gold's proceeds buy only after T+2.
    decision = next(d for d in result.decisions if d.snapshot.at_kst == harvests[0].at_kst)
    available = (decision.snapshot.spendable_usd
                 + decision.snapshot.spendable_krw / (decision.snapshot.fx_quote_krw_per_usd * (1 + plan.fx_spread)))
    immediate = [e for e in result.executions if e.kind == "buy" and e.at_kst == sales[0].at_kst]
    assert sum(e.amount_usd for e in immediate) <= available + 1e-8
    assert any(e.at_kst > sales[0].due_at_kst for e in buys)
    assert any(a.reason == "31-session substitution lock" for a in policy.audit)
    assert harvests[0].estimated_tax_release_krw > harvests[0].harvest_threshold_krw


@pytest.mark.parametrize("model", ["P21", "P22", "P23", "P24"])
def test_future_prices_returns_fx_do_not_change_decision(model: ExecutionModel) -> None:
    bundle = bundle_fixture()
    plan = policy_plan(model)
    assert plan.decision_dates is not None
    book = NativeBook.empty(len(ASSETS))
    book.krw = plan.monthly_krw
    at = plan.decision_dates[0]
    snapshot = known_snapshot(bundle, plan, at, book)
    future = bundle.native.closes > at
    price, fx, usd, krw = (a.copy() for a in (
        bundle.native.price, bundle.native.fx_values, bundle.learning_usd, bundle.learning_krw,
    ))
    price[future] *= 3
    fx[future] *= 2
    usd[future] += 0.03
    krw[future] -= 0.03
    altered = replace(bundle, native=replace(bundle.native, price=price, fx_values=fx, fx_close=fx),
                      learning_usd=usd, learning_krw=krw)
    before, after = (ExecutionPolicy(model, b, plan, False) for b in (bundle, altered))
    assert before(snapshot) == after(snapshot)
    assert before.audit == after.audit
