"""C1-C3 and fresh-per-account D0-D3 policies over immutable snapshots."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from omq.engine.native_decisions import NativeDecision, NativePlan, NativeSnapshot
from omq.research.cash_risk_inputs import CashForecast, FxRule
from omq.research.risk_program_inputs import ASSETS
from omq.strategies.cash_risk_optimization import CashPolicyInfeasible
from omq.strategies.cash_state_costs import current_exposure, incremental_tax, projected_interim

Array = NDArray[np.float64]
type StatePolicyName = Literal["D0_target", "D1_inventory", "D2_tax", "D3_settlement"]


def native_target(weights: Array) -> NativeDecision:
    return NativeDecision(
        dict(zip(ASSETS, weights[:4].tolist(), strict=True)),
        krw_weight=float(weights[4]), usd_weight=float(weights[5]),
    )


@dataclass(frozen=True)
class CashControl:
    name: Literal["C1_KRW", "C1_USD", "C1_BIL"]

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        match self.name:
            case "C1_KRW":
                return NativeDecision({"QQQ": 0.8}, krw_weight=0.2)
            case "C1_USD":
                return NativeDecision({"QQQ": 0.8}, usd_weight=0.2)
            case "C1_BIL":
                return NativeDecision({"QQQ": 0.8, "BIL": 0.2})


@dataclass(frozen=True)
class CurrencyTiming:
    rule: FxRule
    timing: bool

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        month = str(snapshot.at_kst.tz_localize(None).to_period("M"))
        fraction = self.rule.constant_fraction
        if self.timing:
            fraction = 0.5 if self.rule.variances[month] > self.rule.threshold else 1.0
        return NativeDecision({"QQQ": 1.0}, convert_krw_fraction=fraction)


@dataclass(frozen=True)
class CurrencyJoint:
    forecasts: dict[str, CashForecast]
    joint: bool

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        month = str(snapshot.at_kst.tz_localize(None).to_period("M"))
        forecast = self.forecasts[month]
        if snapshot.at_kst < forecast.funding:
            raise CashPolicyInfeasible("C3", month, "forecast not available")
        return native_target(forecast.joint if self.joint else forecast.independent)


@dataclass(slots=True)
class StateAwarePolicy:
    name: StatePolicyName
    forecasts: dict[str, CashForecast]
    plan: NativePlan
    previous: Array = field(default_factory=lambda: np.array([0., 0., 0., 0., 1., 0.]))
    diagnostics: list[dict[str, str | int | float]] = field(default_factory=list)

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        month = str(snapshot.at_kst.tz_localize(None).to_period("M"))
        forecast = self.forecasts[month]
        if snapshot.at_kst < forecast.funding:
            raise CashPolicyInfeasible(self.name, month, "forecast not available")
        current = current_exposure(snapshot)
        candidates = (forecast.desired, current, (forecast.desired + current) / 2,
                      np.array([0., 0., 0., 0., 1., 0.]))
        selected: Array | None = None
        best, chosen = -np.inf, -1
        for index, weights in enumerate(candidates):
            variance = float(weights @ forecast.covariance @ weights)
            if variance > forecast.volatility_cap**2 + 1e-7:
                continue
            interim, sells, buys, fx_cost = projected_interim(snapshot, weights, self.plan)
            if self.name == "D3_settlement" and interim @ forecast.covariance @ interim > forecast.volatility_cap**2 + 1e-7:
                continue
            if self.name == "D0_target":
                cost = self.plan.transaction_cost * float(np.abs(weights[:4] - self.previous[:4]).sum())
                cost += self.plan.fx_spread * abs(float(weights[4] - self.previous[4]))
            else:
                cost = self.plan.transaction_cost * float(sells.sum() + buys.sum()) + fx_cost
            if self.name in ("D2_tax", "D3_settlement"):
                cost += incremental_tax(snapshot, sells, self.plan)
            utility = float(forecast.mean @ weights) - cost
            if utility > best:
                best, selected, chosen = utility, weights.copy(), index
        if selected is None:
            raise CashPolicyInfeasible(self.name, month, "no registered action meets endpoint/interim risk")
        self.previous = selected.copy()
        self.diagnostics.append({"month": month, "action": chosen, "utility": best})
        return native_target(selected)
