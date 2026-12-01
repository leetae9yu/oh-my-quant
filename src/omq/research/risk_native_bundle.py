"""Frozen A-D inputs and per-account native policy construction."""

import json
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.native_decisions import NativeDecision, NativePlan, NativePolicy, NativeSnapshot
from omq.research.cash_risk_inputs import CashForecast, FxRule
from omq.strategies.cash_risk_policies import CashControl, CurrencyJoint, CurrencyTiming, StateAwarePolicy
from scripts.run_regime_mapping import Accounting, Job

ROOT = Path(__file__).resolve().parents[3]
LOCAL = ROOT / "data/processed/risk_lab"
CASH_NAMES = (
    "C1_KRW", "C1_USD", "C1_BIL", "C2_timing", "C2_constant",
    "C3_joint", "C3_independent", "D0_target", "D1_inventory", "D2_tax", "D3_settlement",
)


@dataclass(frozen=True)
class NativeInputs:
    schedules: dict[str, dict[str, dict[str, float]]]
    forecasts: dict[str, CashForecast]
    fx: FxRule


@cache
def inputs() -> NativeInputs:
    schedules = json.loads((LOCAL / "allocation_schedules.json").read_text())
    rule = FxRule(**json.loads((LOCAL / "fx_conversion_rule.json").read_text()))
    forecasts: dict[str, CashForecast] = {}
    with np.load(LOCAL / "cash_forecasts.npz", allow_pickle=False) as saved:
        for i, month in enumerate(saved["month"].tolist()):
            forecasts[month] = CashForecast(
                month, pd.Timestamp(int(saved["funding_ns"][i]), tz="UTC").tz_convert("Asia/Seoul"),
                saved["mean"][i], saved["covariance"][i], float(saved["volatility_cap"][i]),
                saved["desired"][i], saved["joint"][i], saved["independent"][i],
            )
    months = set(pd.period_range("2000-01", "2025-12", freq="M").astype(str))
    if set(forecasts) != months or any(set(schedule) != months for schedule in schedules.values()):
        raise ValueError("Native A-D replay requires complete frozen monthly schedules")
    return NativeInputs(schedules, forecasts, rule)


def native_plan(job: Job) -> NativePlan:
    buy_only = job.candidate in ("SPY", "QQQ", "C2_timing", "C2_constant")
    plan = NativePlan(
        job.window.first, job.window.last,
        rebalance="buy_underweight" if buy_only else "sell_rebalance",
    )
    if job.accounting != Accounting.TAXED:
        plan = replace(plan, capital_gains_rate=0, us_dividend_withholding=0, korean_dividend_tax=False)
    if job.accounting == Accounting.GROSS:
        plan = replace(plan, transaction_cost=0, fx_spread=0)
    return plan


@dataclass(frozen=True)
class SchedulePolicy:
    schedule: dict[str, dict[str, float]]

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        return NativeDecision(self.schedule[str(snapshot.at_kst.tz_localize(None).to_period("M"))])


def policy_for(name: str, plan: NativePlan) -> NativePolicy:
    """Called anew for every replay; never share D's previous-target state."""
    bundle = inputs()
    if name in ("SPY", "QQQ"):
        return lambda snapshot: NativeDecision({name: 1.0})
    if name in bundle.schedules:
        return SchedulePolicy(bundle.schedules[name])
    match name:
        case "C1_KRW" | "C1_USD" | "C1_BIL":
            return CashControl(name)
        case "C2_timing" | "C2_constant":
            return CurrencyTiming(bundle.fx, name == "C2_timing")
        case "C3_joint" | "C3_independent":
            return CurrencyJoint(bundle.forecasts, name == "C3_joint")
        case "D0_target" | "D1_inventory" | "D2_tax" | "D3_settlement":
            return StateAwarePolicy(name, bundle.forecasts, plan)
        case _:
            raise ValueError(f"Unregistered native policy: {name}")
