"""Small causal account helpers for P21-P24; no account state is shared."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Final, final

import numpy as np
import pandas as pd

from omq.engine.native_decisions import NativeAction, NativeDecision, NativePlan, NativeSnapshot
from omq.research.adaptive_math import AdaptiveNumericalError, common_moments, feasibility_guard
from omq.research.adaptive_types import ASSETS, GROWTH, AdaptiveMarketBundle, Array

ANCHOR: Final = {"QQQ": 0.6, "GLD": 0.2, "BIL": 0.2}


@dataclass(frozen=True, slots=True)
class ExecutionAudit:
    at_kst: pd.Timestamp
    prior_close_at_kst: pd.Timestamp
    ready: bool
    action: NativeAction
    reason: str
    tranche_ages: tuple[tuple[pd.Timestamp, int, float], ...] = ()
    planner_sequence: tuple[int, ...] = ()
    planner_scores: tuple[tuple[tuple[int, ...], float], ...] = ()
    forecast_fx: float | None = None
    opportunity_usd: float | None = None
    fit_at_kst: pd.Timestamp | None = None
    estimated_tax_release_krw: float = 0.0
    harvest_threshold_krw: float = 0.0


@lru_cache(maxsize=64)
def funding_dates(plan: NativePlan) -> tuple[pd.Timestamp, ...]:
    return tuple(
        (day + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for day in pd.date_range(plan.first_month, plan.last_month, freq="MS")
    )


def decision_dates(plan: NativePlan) -> tuple[pd.Timestamp, ...]:
    return funding_dates(plan) if plan.decision_dates is None else plan.decision_dates


def position(bundle: AdaptiveMarketBundle, snapshot: NativeSnapshot) -> int:
    index = int(bundle.native.closes.searchsorted(snapshot.prior_close_at_kst))
    if index >= len(bundle.native.closes) or bundle.native.closes[index] != snapshot.prior_close_at_kst:
        raise AdaptiveNumericalError("execution_snapshot", "unknown prior close")
    if snapshot.prior_close_at_kst >= snapshot.at_kst:
        raise AdaptiveNumericalError("execution_snapshot", "prior close must precede decision")
    return index


def anchor(snapshot: NativeSnapshot, gold: str = "GLD") -> NativeDecision:
    weights = np.zeros(len(ASSETS) + 1)
    for ticker, value in ANCHOR.items():
        name = gold if ticker == "GLD" else ticker
        price = snapshot.prices_usd[name]
        if not np.isfinite(price) or price <= 0:
            raise AdaptiveNumericalError("execution_availability", name)
        weights[ASSETS.index(name)] = value
    return target_decision(feasibility_guard(weights))


def target_decision(weights: Array) -> NativeDecision:
    return NativeDecision(
        {ticker: weights.item(i) for i, ticker in enumerate(ASSETS) if weights[i] > 0},
        krw_weight=weights.item(-1),
    )


def fallback(snapshot: NativeSnapshot) -> NativeDecision:
    if not np.isfinite(snapshot.prices_usd["SPY"]):
        raise AdaptiveNumericalError("execution_availability", "SPY")
    return NativeDecision({"SPY": 0.8}, krw_weight=0.2)


def growth_covariance(bundle: AdaptiveMarketBundle, index: int) -> Array | None:
    moments = common_moments(bundle, index, GROWTH)
    return moments.covariance_daily if len(moments.indices) == 3 else None


@dataclass(slots=True)
class Tranche:
    """Mutable remaining *unconverted* capital, dated at its original deposit."""

    at_kst: pd.Timestamp
    remaining_krw: float


@final
class Contributions:
    """Reconcile original funding dates with actual cash at each opportunity."""

    def __init__(self, plan: NativePlan) -> None:
        self.dates = funding_dates(plan)
        self.monthly = plan.monthly_krw
        self.seen = 0
        self.tranches: list[Tranche] = []

    def reconcile(self, snapshot: NativeSnapshot, available: float) -> None:
        count = int(round(snapshot.total_contributed_krw / self.monthly))
        for at in self.dates[self.seen:count]:
            if at > snapshot.at_kst:
                raise AdaptiveNumericalError("execution_funding", "future contribution")
            self.tranches.append(Tranche(at, self.monthly))
        self.seen = count
        self.consume(max(0.0, self.remaining - max(0.0, available)))

    @property
    def remaining(self) -> float:
        return sum(t.remaining_krw for t in self.tranches)

    def consume(self, amount: float) -> None:
        for tranche in self.tranches:
            used = min(amount, tranche.remaining_krw)
            tranche.remaining_krw -= used
            amount -= used
        self.tranches[:] = [t for t in self.tranches if t.remaining_krw > 1e-7]

    def ages(
        self, closes: pd.DatetimeIndex, prior: int,
    ) -> tuple[tuple[pd.Timestamp, int, float], ...]:
        return tuple(
            (t.at_kst, max(0, prior + 1 - int(closes.searchsorted(t.at_kst, side="right"))),
             t.remaining_krw)
            for t in self.tranches
        )
