"""Causal F1/F2 inverse-volatility schedules for the retail ETF universe."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, assert_never, override

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
from numpy.typing import NDArray

from omq.engine.native_decisions import (
    NativeDecision,
    NativePolicy,
    NativeSnapshot,
)
from omq.research.retail_market import TICKERS, RetailMarket

BASE_RISKY: Final = ("SPY", "QQQ", "GLD")
EXPANDED_RISKY: Final = ("SPY", "QQQ", "GLD", "TLT", "IEF", "IWM", "EFA")
RESIDUAL: Final = "BIL"
LOOKBACK: Final = 252
SPY_BUDGET_FRACTION: Final = 0.9
FIRST_MONTH: Final = "2008-06"
LAST_MONTH: Final = "2025-12"
DecisionFrequency = Literal["monthly", "weekly"]


class RetailAllocationError(ValueError):
    __slots__ = ("code", "decision_at_kst", "detail")

    def __init__(
        self,
        code: str,
        detail: str,
        decision_at_kst: pd.Timestamp | None = None,
    ) -> None:
        suffix = "" if decision_at_kst is None else f" at {decision_at_kst}"
        super().__init__(f"{code}: {detail}{suffix}")
        self.code = code
        self.detail = detail
        self.decision_at_kst = decision_at_kst

    @override
    def __str__(self) -> str:
        suffix = "" if self.decision_at_kst is None else f" at {self.decision_at_kst}"
        return f"{self.code}: {self.detail}{suffix}"


@dataclass(frozen=True, slots=True)
class AllocationAudit:
    portfolio: str
    decision_at_kst: pd.Timestamp
    prior_close_at_kst: pd.Timestamp
    window_start_at_kst: pd.Timestamp
    observations: int
    risk_cap_daily: float
    forecast_risk_daily: float
    risky_exposure: float
    inverse_volatility_weights: tuple[float, ...]
    covariance: NDArray[np.float64]
    weights: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class PreparedRetailSchedule:
    portfolio: str
    frequency: DecisionFrequency
    risky_assets: tuple[str, ...]
    decision_dates: tuple[pd.Timestamp, ...]
    targets: Mapping[pd.Timestamp, Mapping[str, float]]
    audits: tuple[AllocationAudit, ...]


@dataclass(frozen=True, slots=True)
class RetailSchedulePolicy:
    targets: Mapping[pd.Timestamp, Mapping[str, float]]

    def __call__(self, snapshot: NativeSnapshot, /) -> NativeDecision:
        try:
            target = self.targets[snapshot.at_kst]
        except KeyError as error:
            raise RetailAllocationError(
                "missing_target", "no prepared target for native decision",
                snapshot.at_kst,
            ) from error
        return NativeDecision(target)


def policy_factory(
    schedule: PreparedRetailSchedule,
) -> Callable[[], NativePolicy]:
    """Create a fresh immutable native policy for one account replay."""
    return lambda: RetailSchedulePolicy(schedule.targets)


def decision_dates(
    frequency: DecisionFrequency,
    first_month: str = FIRST_MONTH,
    last_month: str = LAST_MONTH,
) -> tuple[pd.Timestamp, ...]:
    """Return fixed 09:00 KST decision timestamps over inclusive month bounds."""
    first = pd.Timestamp(f"{first_month}-01")
    last = pd.Timestamp(f"{last_month}-01")
    end = last + pd.offsets.MonthEnd(1)
    match frequency:
        case "monthly":
            days = pd.date_range(first, last, freq="MS") + pd.offsets.BDay(0)
        case "weekly":
            days = pd.date_range(first, end, freq="W-MON")
        case unreachable:
            assert_never(unreachable)
    return tuple(
        day.tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for day in days
    )


def _largest_feasible_exposure(
    risky: NDArray[np.float64],
    covariance: NDArray[np.float64],
    risk_cap: float,
    *,
    at: pd.Timestamp,
) -> float:
    bil = np.zeros(len(risky) + 1)
    bil[-1] = 1.0
    full_risky = np.r_[risky, 0.0]
    direction = full_risky - bil
    a = float(direction @ covariance @ direction)
    b = float(2 * bil @ covariance @ direction)
    c = float(bil @ covariance @ bil - risk_cap**2)

    def feasible(exposure: float) -> bool:
        return a * exposure**2 + b * exposure + c <= 1e-15

    if feasible(1.0):
        return 1.0
    candidates = [0.0]
    if abs(a) <= 1e-18:
        if abs(b) > 1e-18:
            candidates.append(-c / b)
    else:
        discriminant = b**2 - 4 * a * c
        if discriminant >= 0:
            root = float(np.sqrt(discriminant))
            candidates.extend(((-b - root) / (2 * a), (-b + root) / (2 * a)))
    valid = [
        min(1.0, max(0.0, value))
        for value in candidates
        if -1e-12 <= value <= 1 + 1e-12
        and feasible(min(1.0, max(0.0, value)))
    ]
    if not valid:
        raise RetailAllocationError(
            "policy_infeasible",
            "no risky/BIL mixture satisfies the 0.9 SPY volatility budget",
            at,
        )
    return max(valid)


def _target(
    returns: NDArray[np.float64],
    risky_assets: tuple[str, ...],
    *,
    at: pd.Timestamp,
) -> tuple[dict[str, float], float, float, float, NDArray[np.float64], tuple[float, ...]]:
    positions = [TICKERS.index(ticker) for ticker in (*risky_assets, RESIDUAL)]
    values = returns[:, positions]
    sample = np.cov(values, rowvar=False, ddof=1)
    covariance = 0.5 * (sample + np.diag(np.diag(sample)))
    volatilities = np.std(values[:, :-1], axis=0, ddof=1)
    if (
        not np.isfinite(covariance).all()
        or not np.isfinite(volatilities).all()
        or (volatilities <= 0).any()
    ):
        raise RetailAllocationError(
            "moment_estimate", "252 daily returns do not define finite positive risk",
            at,
        )
    inverse = 1 / volatilities
    risky = inverse / inverse.sum()
    spy = values[:, positions.index(TICKERS.index("SPY"))]
    risk_cap = SPY_BUDGET_FRACTION * float(np.std(spy, ddof=1))
    exposure = _largest_feasible_exposure(risky, covariance, risk_cap, at=at)
    combined = np.r_[exposure * risky, 1 - exposure]
    forecast = float(np.sqrt(max(0.0, combined @ covariance @ combined)))
    weights = {
        ticker: float(weight)
        for ticker, weight in zip((*risky_assets, RESIDUAL), combined, strict=True)
    }
    return weights, exposure, risk_cap, forecast, covariance, tuple(risky.tolist())


def prepare_schedule(
    market: RetailMarket,
    portfolio: str,
    risky_assets: tuple[str, ...],
    frequency: DecisionFrequency,
    first_month: str = FIRST_MONTH,
    last_month: str = LAST_MONTH,
) -> PreparedRetailSchedule:
    """Estimate each target from exactly 252 completed prior USD closes."""
    dates = decision_dates(frequency, first_month, last_month)
    targets: dict[pd.Timestamp, Mapping[str, float]] = {}
    audits: list[AllocationAudit] = []
    closes = market.native.closes
    for decision in dates:
        end = int(closes.searchsorted(decision, side="right")) - 1
        start = end - LOOKBACK + 1
        if start < 0:
            raise RetailAllocationError(
                "warmup", f"fewer than {LOOKBACK} completed closes", decision,
            )
        history = market.total_returns[start:end + 1]
        weights, exposure, cap, risk, covariance, inverse = _target(
            history, risky_assets, at=decision,
        )
        frozen = MappingProxyType(weights)
        targets[decision] = frozen
        audits.append(AllocationAudit(
            portfolio, decision, closes[end], closes[start], LOOKBACK,
            cap, risk, exposure, inverse, covariance, frozen,
        ))
    return PreparedRetailSchedule(
        portfolio, frequency, risky_assets, dates,
        MappingProxyType(targets), tuple(audits),
    )


def prepare_retail_schedules(
    market: RetailMarket,
) -> Mapping[str, PreparedRetailSchedule]:
    """Prepare the three preregistered F1/F2 schedules without replaying cohorts."""
    schedules = {
        "F1_BASE_MONTHLY": prepare_schedule(
            market, "F1_BASE_MONTHLY", BASE_RISKY, "monthly",
        ),
        "F1_EXPANDED_MONTHLY": prepare_schedule(
            market, "F1_EXPANDED_MONTHLY", EXPANDED_RISKY, "monthly",
        ),
        "F2_EXPANDED_WEEKLY": prepare_schedule(
            market, "F2_EXPANDED_WEEKLY", EXPANDED_RISKY, "weekly",
        ),
    }
    return MappingProxyType(schedules)
