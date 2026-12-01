from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.engine.native_constraints import NativeBuyRestriction
from omq.engine.native_decisions import NativeDecision, NativeObservation, NativePlan
from omq.engine.native_ledger import run_native_dca
from omq.research.adaptive_accounts import DrawdownPolicy, SignalPolicy
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_registry import Cadence, decision_dates
from omq.research.adaptive_types import ASSETS, PreparedSignals
from tests.test_adaptive_allocation import synthetic_bundle


def test_deposits_do_not_raise_unitized_wealth_and_integrator_recovers() -> None:
    policy = DrawdownPolicy(synthetic_bundle(), "P18")
    at = pd.Timestamp("2000-01-01", tz="Asia/Seoul")
    policy.observe_close(NativeObservation(at, 100, 100))
    policy.observe_close(NativeObservation(at + pd.Timedelta(days=1), 190, 100))
    assert policy.wealth == pytest.approx(.9)
    assert policy.peak == 1
    assert policy.integral == pytest.approx(.002)
    policy.observe_close(NativeObservation(at + pd.Timedelta(days=2), 190 / .9, 0))
    assert policy.wealth == pytest.approx(1)
    assert policy.integral == pytest.approx(.00196)
    assert DrawdownPolicy(policy.bundle, "P18").integral == 0


def test_native_weekly_account_observes_daily_without_off_cadence_actions() -> None:
    bundle = synthetic_bundle()
    dates = decision_dates(bundle.native, Cadence.WEEKLY, "2000-01-01", "2000-03-01")
    policy = DrawdownPolicy(bundle, "P17")
    result = run_native_dca(
        bundle.native, NativePlan(
            "2000-01-01", "2000-03-01", decision_dates=dates, transaction_cost=0, fx_spread=0,
        ), policy_factory=lambda: policy,
        buy_restrictions=(NativeBuyRestriction("QLD", "QQQ"),),
    )
    assert result.contributions == 3
    assert len(policy.audit) == len(result.decisions) == len(dates)
    assert policy.wealth == pytest.approx(1)
    assert policy.audit[0].raw[ASSETS.index("QLD")] == .5
    assert policy.audit[0].mapped[ASSETS.index("QLD")] == 0
    assert policy.audit[0].final[ASSETS.index("QQQ")] == 1


def test_uncomputed_signal_cannot_masquerade_as_warmup() -> None:
    bundle = synthetic_bundle()
    shape = (len(bundle.native.closes), 24)
    signal = PreparedSignals("P20", np.full(shape, np.nan), np.zeros(shape[0], bool), np.zeros(shape[0], bool), {})
    plan = NativePlan("2000-01-01", "2000-02-01")
    with pytest.raises(AdaptiveNumericalError, match="uncomputed"):
        _ = run_native_dca(bundle.native, plan, policy_factory=lambda: SignalPolicy(bundle, signal))
    fallback = replace(signal, computed=np.ones(shape[0], bool))
    result = run_native_dca(bundle.native, plan, policy_factory=lambda: SignalPolicy(bundle, fallback))
    first = result.decisions[0].decision
    assert isinstance(first, NativeDecision)
    assert first.security_weights["SPY"] == .8
