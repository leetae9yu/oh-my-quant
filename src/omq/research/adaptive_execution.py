"""Frozen P21-P24 account policies for the native executor.

Public factory: make_execution_policy(model, bundle, plan, *, control=False).
Every call creates fresh mutable policy/audit state. P23 shares only the bounded,
read-only market AR cache documented in adaptive_execution_fx.

Required plans: sell_band=0 throughout; P23 rebalance='buy_underweight',
P21/P22/P24 rebalance='sell_rebalance'; sellable=None. Supply the actual cadence
decision_dates (including the account's initial funding decision). Funding stays
monthly. Fractional shares/min_trade_usd and cost/tax sensitivity settings are
honored, not overwritten. Parent replay passes bundle.share_multipliers and its
registered NativeBuyRestriction/NativeMandatoryExit contracts to run_native_dca.
"""

from typing import Literal, assert_never, final
from math import floor

import numpy as np
import pandas as pd

from omq.engine.native_decisions import (
    NativeAction, NativeDecision, NativeHold, NativePlan, NativePolicy, NativeSnapshot,
)
from omq.engine.portfolio_dca import _settlement
from omq.research.adaptive_execution_book import SaleBasisHistory
from omq.research.adaptive_execution_box import box_action
from omq.research.adaptive_execution_common import (
    Contributions, ExecutionAudit, anchor, decision_dates, fallback, growth_covariance, position,
)
from omq.research.adaptive_execution_fx import forecast, prepare_execution_market
from omq.research.adaptive_execution_planner import plan_tracking
from omq.research.adaptive_math import AdaptiveNumericalError, eligible_indices
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle

type ExecutionModel = Literal["P21", "P22", "P23", "P24"]


@final
class ExecutionPolicy:
    """One account only; audit rows contain scalars and actions, never a market."""

    def __init__(
        self, model: ExecutionModel, bundle: AdaptiveMarketBundle, plan: NativePlan, control: bool,
    ) -> None:
        required = "buy_underweight" if model == "P23" else "sell_rebalance"
        if plan.rebalance != required or plan.sell_band != 0 or plan.sellable is not None:
            raise AdaptiveNumericalError(
                "execution_plan", f"{model} requires {required}, sell_band=0 and sellable=None",
            )
        self.model: ExecutionModel = model
        self.bundle, self.plan, self.control = bundle, plan, control
        self.allowed = frozenset(decision_dates(plan))
        self.contributions = Contributions(plan)
        self.audit: list[ExecutionAudit] = []
        self.basis_history = SaleBasisHistory()
        self.preparation = prepare_execution_market(bundle) if model == "P23" else None
        self.gold = "GLD"
        self.switch_position: int | None = None
        self.last_at: pd.Timestamp | None = None
        self.risk_krw = 0.0

    def __call__(self, snapshot: NativeSnapshot, /) -> NativeAction:
        if snapshot.at_kst not in self.allowed:
            return NativeHold()
        if self.last_at is not None and snapshot.at_kst <= self.last_at:
            raise AdaptiveNumericalError("execution_order", "account decisions must increase")
        self.last_at = snapshot.at_kst
        index = position(self.bundle, snapshot)
        covariance = growth_covariance(self.bundle, index)
        ready = covariance is not None
        match self.model:
            case "P23":
                if self.preparation is None:
                    raise AdaptiveNumericalError("P23_preparation", "missing market preparation")
                prediction = forecast(self.preparation, self.bundle, index) if ready else None
                ready = ready and prediction is not None
                self.risk_krw = min(self.risk_krw, snapshot.spendable_krw)
                self.contributions.reconcile(snapshot, snapshot.spendable_krw - self.risk_krw)
            case "P24":
                ready = ready and len(eligible_indices(self.bundle, index, ("GLD", "IAU"))) == 2
                prediction = None
            case "P21" | "P22":
                prediction = None
                self.contributions.reconcile(
                    snapshot, snapshot.spendable_krw + snapshot.spendable_usd * snapshot.fx_known_krw_per_usd,
                )
            case unreachable:
                assert_never(unreachable)
        if not ready:
            action = fallback(snapshot)
            # C-F's retained KRW is mandated risk capital, not an FX-timing tranche.
            if self.model == "P23":
                self.contributions.consume(self.contributions.remaining)
                self.risk_krw = min(
                    0.2 * snapshot.nav_krw,
                    snapshot.spendable_krw + snapshot.spendable_usd * snapshot.fx_known_krw_per_usd,
                )
            self.audit.append(ExecutionAudit(snapshot.at_kst, snapshot.prior_close_at_kst, False, action, "C-F warmup"))
            if self.model == "P22":
                self.basis_history.remember(self.bundle, snapshot)
            return action
        g = anchor(snapshot, self.gold)
        reason = "matched anchor control"
        ages = ()
        sequence: tuple[int, ...] = ()
        scores: tuple[tuple[tuple[int, ...], float], ...] = ()
        f, b, fit_at = None, None, None
        release, threshold = 0.0, 0.0
        match self.model:
            case "P21":
                assert covariance is not None
                action = g if self.control else box_action(snapshot, covariance, self.contributions.remaining)
                reason = "anchor control" if self.control else "minimum-L1 box or contribution-only inaction"
            case "P22":
                assert covariance is not None
                action, sequence, scores = plan_tracking(
                    self.bundle, self.plan, snapshot, covariance, self.basis_history, self.control,
                )
                self.basis_history.remember(self.bundle, snapshot)
                reason = "one-stage planner" if self.control else "two-stage receding horizon"
            case "P23":
                assert prediction is not None
                fit, f, b = prediction
                fit_at = fit.fit_at_kst
                ages = self.contributions.ages(self.bundle.native.closes, index)
                released = sum(
                    amount for _, age, amount in ages if self.control or f >= -b or age >= 21
                )
                fraction = min(1.0, released / snapshot.spendable_krw) if snapshot.spendable_krw > 0 else 0.0
                action = NativeDecision(g.security_weights, convert_krw_fraction=fraction)
                reason = "immediate conversion control" if self.control else (
                    "forecast conversion" if f >= -b else "mature tranche conversion" if released else "defer FX"
                )
                # Native conversion is exact at the decision, independent of
                # later whole-share fills. Cash now in USD is not an FX tranche.
                self.contributions.consume(released)
            case "P24":
                action = g
                if not self.control:
                    action, reason, release, threshold = self._harvest(snapshot, index)
            case unreachable:
                assert_never(unreachable)
        self.audit.append(ExecutionAudit(
            snapshot.at_kst, snapshot.prior_close_at_kst, True, action, reason,
            ages, sequence, scores, f, b, fit_at, release, threshold,
        ))
        return action

    def _harvest(
        self, snapshot: NativeSnapshot, index: int,
    ) -> tuple[NativeDecision, str, float, float]:
        g = anchor(snapshot, self.gold)
        if self.switch_position is not None and index - self.switch_position < 31:
            return g, "31-session substitution lock", 0.0, 0.0
        if snapshot.shares[self.gold] <= 0:
            return g, "no gold holding", 0.0, 0.0
        if any(e.kind == "purchase" and e.ticker == self.gold for e in snapshot.pending_events):
            return g, "gold purchase basis unsettled", 0.0, 0.0
        execution = int(self.bundle.native.closes.searchsorted(snapshot.at_kst, side="right"))
        settlement = _settlement(self.bundle.native, execution)
        year = snapshot.at_kst.tz_convert("America/New_York").year
        if settlement.tz_convert("America/New_York").year != year:
            return g, "sale would settle in another tax year", 0.0, 0.0
        taxable = max(0.0, snapshot.realized_gain_by_year_krw.get(year, 0.0)
                      - self.plan.annual_gain_exemption_krw)
        notional = snapshot.shares[self.gold] * snapshot.prices_usd[self.gold] * snapshot.fx_quote_krw_per_usd
        loss = snapshot.basis_finalized_krw[self.gold] - notional * (1 - self.plan.transaction_cost)
        if loss <= 0 or taxable <= 0:
            return g, "no loss or no settled taxable gain", 0.0, 0.0
        history = self.bundle.learning_krw[index - 251:index + 1]
        difference = history[:, ASSETS.index("GLD")] - history[:, ASSETS.index("IAU")]
        release = self.plan.capital_gains_rate * min(loss, taxable)
        threshold = 0.002 * notional + 2 * 21 * float(np.var(difference)) * notional
        if release <= threshold:
            return g, "tax release does not exceed switch costs", release, threshold
        quantity = snapshot.shares[self.gold]
        if not self.plan.fractional_shares:
            quantity = float(floor(quantity))
            if quantity != snapshot.shares[self.gold]:
                return g, "whole-share rule cannot fully exit gold", release, threshold
        if quantity <= 0 or quantity * snapshot.prices_usd[self.gold] < self.plan.min_trade_usd:
            return g, "gold sale below native order minimum", release, threshold
        self.gold = "IAU" if self.gold == "GLD" else "GLD"
        self.switch_position = execution
        return anchor(snapshot, self.gold), "harvest finalized pooled loss", release, threshold


def make_execution_policy(
    model: Literal["P21", "P22", "P23", "P24"], bundle: AdaptiveMarketBundle,
    plan: NativePlan, *, control: bool = False,
) -> NativePolicy:
    """Create fresh mutable policy state; `.audit` exposes causal decisions."""
    return ExecutionPolicy(model, bundle, plan, control)
