"""Nominal-signal execution and fresh-account P17/P18 drawdown feedback."""

from dataclasses import dataclass
from typing import Literal, cast, final

import numpy as np
import pandas as pd

from omq.engine.native_constraints import settled_collateral_krw
from omq.engine.native_decisions import NativeDecision, NativeObservation, NativeSnapshot
from omq.research.adaptive_math import AdaptiveNumericalError, eligible_indices, feasibility_guard
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array, PreparedSignals


@dataclass(frozen=True, slots=True)
class TargetAudit:
    at_kst: pd.Timestamp
    ready: bool
    raw: Array
    mapped: Array
    final: Array
    wealth: float = 1.0
    peak: float = 1.0
    integral: float = 0.0


def readiness_reference() -> Array:
    result = np.zeros(len(ASSETS) + 1)
    result[ASSETS.index("SPY")], result[-1] = .8, .2
    return result


def target_action(
    bundle: AdaptiveMarketBundle, position: int, snapshot: NativeSnapshot, raw: Array,
) -> tuple[NativeDecision, Array, Array]:
    """Validate a model output, apply account QLD access, then feasibility."""
    if (
        raw.shape != (len(ASSETS) + 1,) or not np.isfinite(raw).all()
        or raw.min() < -1e-8 or abs(float(raw.sum()) - 1) > 1e-8
    ):
        raise AdaptiveNumericalError("account_target", "invalid nominal capital weights")
    mapped: Array = np.maximum(raw, 0)
    mapped /= mapped.sum()
    qld, qqq = ASSETS.index("QLD"), ASSETS.index("QQQ")
    listed = (
        position >= 251
        and bundle.actual_mask[position - 251:position + 1, qld].all()
        and np.isfinite(bundle.learning_usd[position - 251:position + 1, qld]).all()
    )
    if mapped[qld] and (not listed or settled_collateral_krw(snapshot) < 10_000_000):
        mapped[qqq] += mapped[qld]
        mapped[qld] = 0
    final = feasibility_guard(mapped)
    if any(final[j] > 0 and not np.isfinite(snapshot.prices_usd[name]) for j, name in enumerate(ASSETS)):
        raise AdaptiveNumericalError("account_target", "target requires an unavailable execution instrument")
    decision = NativeDecision(
        {name: final.item(j) for j, name in enumerate(ASSETS) if final[j] > 0},
        krw_weight=final.item(-1),
    )
    return decision, mapped, final


@final
class SignalPolicy:
    def __init__(self, bundle: AdaptiveMarketBundle, signal: PreparedSignals) -> None:
        self.bundle = bundle
        self.signal = signal
        self.audit: list[TargetAudit] = []

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        position = int(self.bundle.native.closes.searchsorted(snapshot.prior_close_at_kst))
        if not self.signal.computed[position]:
            raise AdaptiveNumericalError(self.signal.name, "requested an uncomputed origin")
        failure = self.signal.forecasts.get("fit_failure")
        if failure is not None and failure.item(position):
            raise AdaptiveNumericalError(
                self.signal.name, f"registered fit failed at origin {snapshot.prior_close_at_kst}; see fit audit",
            )
        ready = self.signal.ready.item(position)
        selected = cast(Array, np.take(self.signal.weights, position, axis=0))
        raw = selected.copy() if ready else readiness_reference()
        action, mapped, final = target_action(self.bundle, position, snapshot, raw)
        self.audit.append(TargetAudit(snapshot.at_kst, ready, raw, mapped, final))
        return action


@final
class DrawdownPolicy:
    """Update state at all completed closes, emit actions only when called."""

    def __init__(
        self, bundle: AdaptiveMarketBundle, model: Literal["P17", "P18"], *, control: bool = False,
    ) -> None:
        self.bundle, self.model, self.control = bundle, model, control
        self.wealth = self.peak = 1.0
        self.integral = 0.0
        self.previous_nav: float | None = None
        self.audit: list[TargetAudit] = []

    def observe_close(self, observation: NativeObservation) -> None:
        if self.previous_nav is not None:
            change = (observation.nav_krw - observation.external_flow_krw) / self.previous_nav
            if not np.isfinite(change) or change <= 0:
                raise AdaptiveNumericalError(self.model, "nonpositive unitized account wealth")
            self.wealth *= change
            self.peak = max(self.peak, self.wealth)
            self.integral = .98 * self.integral + .02 * (1 - self.wealth / self.peak)
        self.previous_nav = observation.nav_krw

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        position = int(self.bundle.native.closes.searchsorted(snapshot.prior_close_at_kst))
        names = ("SPY", "QQQ", "GLD") if self.model == "P17" else ("SPY", "QQQ", "GLD", "BIL")
        ready = len(eligible_indices(self.bundle, position, names)) == len(names)
        raw = np.zeros(len(ASSETS) + 1)
        qqq, gld, bil, qld = (ASSETS.index(name) for name in ("QQQ", "GLD", "BIL", "QLD"))
        if not ready:
            raw = readiness_reference()
        elif self.model == "P17":
            cushion = .20 if self.control else max(0.0, 1 - .80 * self.peak / self.wealth)
            equity = min(1.50, 8 * cushion)
            if equity <= 1:
                raw[qqq], raw[gld], raw[-1] = equity, .20 * (1 - equity), .80 * (1 - equity)
            else:
                raw[qld], raw[qqq] = equity - 1, 2 - equity
        else:
            drawdown = 1 - self.wealth / self.peak
            equity = .85 if self.control else min(.95, max(.10, .85 - 2 * drawdown - 3 * self.integral))
            raw[qqq], raw[gld], raw[bil] = equity, .50 * (1 - equity), .50 * (1 - equity)
        action, mapped, final = target_action(self.bundle, position, snapshot, raw)
        self.audit.append(TargetAudit(
            snapshot.at_kst, ready, raw, mapped, final, self.wealth, self.peak, self.integral,
        ))
        return action
