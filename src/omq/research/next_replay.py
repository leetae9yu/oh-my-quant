"""Shared real-market replay and path diagnostics for the nine fixed policies."""

import json
import resource
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Final, override

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import run_portfolio_dca
from omq.research.conditional_inputs import execution_markets
from scripts.run_conditional_policy import EPISODES
from scripts.run_regime_mapping import Accounting, Job, Scalar, plan_for

ROOT: Final = Path(__file__).resolve().parents[3]
LOCAL: Final = ROOT / "data/processed/next_experiments"
FAMILIES: Final = {"h1": ("M00", "M01", "M10", "M11"), "h2": ("K0", "K1"), "h3": ("V0", "V1", "V2")}


@dataclass(frozen=True, slots=True)
class ScheduleInputError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class ReplayOutput:
    metrics: dict[str, Scalar]
    episodes: list[dict[str, Scalar]]
    monthly_logs: dict[str, float]
    daily_dates: list[str]
    daily_returns: list[float]


def load_schedules(directory: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Reject incomplete families, missing months and untradeable target weights."""
    schedules: dict[str, dict[str, dict[str, float]]] = {}
    months = set(pd.period_range("2000-01", "2025-12", freq="M").astype(str))
    for family, names in FAMILIES.items():
        with (directory / f"{family}_schedules.json").open() as handle:
            part: dict[str, dict[str, dict[str, float]]] = json.load(handle)
        if set(part) != set(names):
            raise ScheduleInputError(f"{family}: expected {names}, received {sorted(part)}")
        for name, schedule in part.items():
            if set(schedule) != months:
                raise ScheduleInputError(f"{name}: incomplete 2000-2025 monthly schedule")
            for month, weights in schedule.items():
                values = np.array(list(weights.values()), dtype=float)
                if not set(weights) <= {"QQQ", "QLD", "GLD", "BIL"}:
                    raise ScheduleInputError(f"{name} {month}: unsupported assets")
                if not np.isfinite(values).all() or np.any(values < -1e-10) or not np.isclose(values.sum(), 1, atol=1e-8):
                    raise ScheduleInputError(f"{name} {month}: invalid weights")
                qld = weights.get("QLD", 0.0)
                if (month < "2006-07" and qld != 0) or qld > 0.5 + 1e-8 or weights.get("QQQ", 0) + 2 * qld > 1.5 + 1e-8:
                    raise ScheduleInputError(f"{name} {month}: QLD eligibility or exposure violation")
        schedules.update(part)
    return schedules


@cache
def schedules() -> dict[str, dict[str, dict[str, float]]]:
    return load_schedules(LOCAL)


def initialize() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    _ = execution_markets()
    _ = schedules()


def replay(job: Job) -> ReplayOutput:
    """Execute unchanged economics; record invested exposure only for full taxed paths."""
    schedule = None if job.candidate in ("SPY", "QQQ") else schedules()[job.candidate]
    trace = job.window.horizon == "full" and job.accounting == Accounting.TAXED
    plan = replace(plan_for(job, schedule), record_weights=trace)
    result = run_portfolio_dca(execution_markets()[job.cohort], plan)
    metrics: dict[str, Scalar] = {
        "cohort": job.cohort, "candidate": job.candidate, "horizon": job.window.horizon,
        "first": job.window.first, "last": job.window.last, "accounting": job.accounting.value,
        "xirr": result.xirr, "vol": result.vol, "mdd": result.mdd, "cvar95": result.cvar95,
        "twr_cagr": result.twr_cagr, "paid_krw": result.paid_krw,
        "terminal_krw": result.terminal_krw, "contributions": result.contributions,
        "sale_krw": result.rebalance_sale_proceeds_krw,
        "capital_tax_krw": result.capital_gains_tax_krw,
        "dividend_tax_krw": result.us_withheld_krw + result.korean_dividend_tax_krw,
        "average_nav_krw": result.average_nav_krw,
        "annual_sale_to_nav": result.rebalance_sale_proceeds_krw / result.average_nav_krw / (result.contributions / 12),
    }
    episodes: list[dict[str, Scalar]] = []
    monthly: dict[str, float] = {}
    dates: list[str] = []
    daily_returns: list[float] = []
    if trace:
        series = result.daily_twr_krw
        us_dates = pd.DatetimeIndex(series.index).tz_convert("America/New_York")
        years = us_dates.year
        for name, (first, last) in EPISODES.items():
            if int(job.window.first[:4]) > first:
                continue
            selected = series.loc[(years >= first) & (years <= last)].to_numpy(dtype=float)
            wealth = np.r_[1.0, np.cumprod(1 + selected)]
            episodes.append({
                "cohort": job.cohort, "candidate": job.candidate, "episode": name,
                "sessions": len(selected), "twr_krw": float(wealth[-1] - 1),
                "mdd": float((wealth / np.maximum.accumulate(wealth) - 1).min()),
            })
        logs = pd.Series(np.log1p(series.to_numpy(dtype=float)), index=series.index).groupby(
            us_dates.tz_localize(None).to_period("M")
        ).sum()
        monthly = {str(month): float(value) for month, value in logs.items()}
        dates = [str(day) for day in series.index]
        daily_returns = series.to_numpy(dtype=float).tolist()
        holdings = result.daily_weights
        if holdings is None:
            raise ScheduleInputError("Full taxed replay must record invested weights")
        exposure = holdings["SPY"] + holdings["QQQ"] + 2 * holdings["QLD"]
        metrics.update({
            "mean_equity_exposure": float(exposure.mean()),
            "max_equity_exposure": float(exposure.max()),
            "mean_gld_weight": float(holdings["GLD"].mean()),
            "mean_bil_weight": float(holdings["BIL"].mean()),
            "max_qld_weight": float(holdings["QLD"].max()),
            "mean_residual_cash_weight": float((1 - holdings.sum(axis=1)).mean()),
        })
    return ReplayOutput(metrics, episodes, monthly, dates, daily_returns)
