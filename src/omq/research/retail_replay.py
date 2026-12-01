"""F1/F2 native replays at actual per-share closes, including share-unit changes."""

import json
import resource
from dataclasses import dataclass, replace
from functools import cache
from typing import Literal

import numpy as np
import pandas as pd

from omq.engine.native_decisions import NativeDecision, NativeLedgerError, NativePlan
from omq.engine.native_ledger import run_native_dca
from omq.research.retail_market import RetailMarket, load_retail_market
from omq.research.risk_native_bundle import ROOT
from omq.research.risk_native_replay import NativeReplay, Scalar
from omq.strategies.retail_allocations import RetailSchedulePolicy
from scripts.run_conditional_policy import EPISODES
from scripts.run_regime_mapping import Accounting, Window

NAMES = {
    "F_base_monthly": "F1_BASE_MONTHLY",
    "F_expanded_monthly": "F1_EXPANDED_MONTHLY",
    "F_expanded_weekly": "F2_EXPANDED_WEEKLY",
}
type Sensitivity = Literal["base", "whole10", "cost30bps"]


@dataclass(frozen=True)
class RetailJob:
    candidate: str
    window: Window
    accounting: Accounting = Accounting.TAXED
    sensitivity: Sensitivity = "base"


@dataclass(frozen=True)
class RetailInputs:
    market: RetailMarket
    targets: dict[str, dict[pd.Timestamp, dict[str, float]]]


@cache
def retail_inputs() -> RetailInputs:
    payload = json.loads((ROOT / "data/processed/risk_lab/retail_program/retail_schedules.json").read_text())
    targets = {
        name: {pd.Timestamp(at): weights for at, weights in payload[key]["targets"].items()}
        for name, key in NAMES.items()
    }
    return RetailInputs(load_retail_market(ROOT), targets)


def initialize_retail() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    _ = retail_inputs()


def retail_plan(job: RetailJob, bundle: RetailInputs) -> NativePlan:
    """Slice known execution calendars, not account state or realized targets."""
    benchmark = job.candidate in ("SPY", "QQQ")
    dates: tuple[pd.Timestamp, ...] | None = None
    if not benchmark:
        start = (pd.Timestamp(job.window.first) + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        end = (pd.Timestamp(job.window.last) + pd.offsets.MonthBegin(1)).tz_localize("America/New_York")
        closes = bundle.market.native.closes
        liquidation = int(closes.searchsorted(end, side="left")) - 1
        dates = tuple(
            at for at in bundle.targets[job.candidate]
            if at >= start and int(closes.searchsorted(at, side="right")) <= liquidation
        )
    plan = NativePlan(
        job.window.first, job.window.last,
        rebalance="buy_underweight" if benchmark else "sell_rebalance",
        decision_dates=dates, fractional_shares=job.sensitivity != "whole10",
        min_trade_usd=10 if job.sensitivity == "whole10" else 0,
        transaction_cost=0.003 if job.sensitivity == "cost30bps" else 0.001,
    )
    if job.accounting != Accounting.TAXED:
        plan = replace(plan, capital_gains_rate=0, us_dividend_withholding=0, korean_dividend_tax=False)
    if job.accounting == Accounting.GROSS:
        plan = replace(plan, transaction_cost=0, fx_spread=0)
    return plan


def replay_retail(job: RetailJob) -> NativeReplay:
    bundle = retail_inputs()
    plan = retail_plan(job, bundle)
    metrics: dict[str, Scalar] = {
        "cohort": "retail_2008", "candidate": job.candidate,
        "first": job.window.first, "last": job.window.last, "horizon": job.window.horizon,
        "accounting": job.accounting.value, "sensitivity": job.sensitivity,
        "status": "complete", "failure": "",
    }
    policy = (
        (lambda snapshot: NativeDecision({job.candidate: 1.0}))
        if job.candidate in ("SPY", "QQQ")
        else RetailSchedulePolicy(bundle.targets[job.candidate])
    )
    try:
        result = run_native_dca(
            replace(bundle.market.native, price=bundle.market.actual_price_usd),
            plan, policy_factory=lambda: policy, share_multipliers=bundle.market.share_multiplier,
        )
    except NativeLedgerError as error:
        metrics.update({
            "status": "execution_failure", "failure": str(error),
            "xirr": None, "vol": None, "mdd": None, "cvar95": None,
        })
        return NativeReplay(metrics, [], {}, [])
    holdings = result.daily_weights
    assert holdings is not None, "Native execution must retain its holdings trace"
    metrics.update({
        "xirr": result.xirr, "vol": result.vol, "mdd": result.mdd, "cvar95": result.cvar95,
        "twr_cagr": result.twr_cagr, "paid_krw": result.paid_krw,
        "terminal_krw": result.terminal_krw, "contributions": result.contributions,
        "sale_krw": result.rebalance_sale_proceeds_krw,
        "capital_tax_krw": result.capital_gains_tax_krw,
        "dividend_tax_krw": result.us_withheld_krw + result.korean_dividend_tax_krw,
        "annual_sale_to_nav": result.rebalance_sale_proceeds_krw / result.average_nav_krw / (result.contributions / 12),
        "mean_security_weight": float(holdings.sum(axis=1).mean()),
        "mean_krw_cash_weight": float(result.daily_cash.krw_weight.mean()),
        "mean_spendable_usd_weight": float(result.daily_cash.usd_weight.mean()),
        "max_pending_sale_weight": float(result.daily_cash.pending_sales_weight.max()),
        "fx_cost_krw": sum(event.fee_krw for event in result.executions),
        "decisions": len(result.decisions),
        "buys": sum(event.kind == "buy" for event in result.executions),
        "sells": sum(event.kind == "sell" for event in result.executions),
        "fill_price": "actual CRSP per-share close",
        "cash_in_lieu": "action-day close approximation, no discretionary fee",
    })
    monthly: dict[str, float] = {}
    episodes: list[dict[str, Scalar]] = []
    if job.window.horizon == "full" and job.accounting == Accounting.TAXED:
        series = result.daily_twr_krw
        dates = pd.DatetimeIndex(series.index).tz_convert("America/New_York")
        logs = pd.Series(np.log1p(series.to_numpy(dtype=float)), index=dates.tz_localize(None).to_period("M"))
        monthly = {str(month): float(value) for month, value in logs.groupby(level=0).sum().items()}
        for name, (first, last) in EPISODES.items():
            if last < 2008:
                continue
            selected = series.loc[(dates.year >= first) & (dates.year <= last)].to_numpy(dtype=float)
            wealth = np.r_[1.0, np.cumprod(1 + selected)]
            episodes.append({
                "cohort": "retail_2008", "candidate": job.candidate, "sensitivity": job.sensitivity,
                "episode": name, "sessions": len(selected), "twr_krw": float(wealth[-1] - 1),
                "mdd": float((wealth / np.maximum.accumulate(wealth) - 1).min()),
            })
    return NativeReplay(metrics, episodes, monthly, [])
