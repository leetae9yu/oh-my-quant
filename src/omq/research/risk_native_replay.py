"""Native account replays and aggregate-only scientific outputs."""

import resource
from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.engine.native_decisions import NativeLedgerError
from omq.engine.native_ledger import run_native_dca
from omq.research.conditional_inputs import execution_markets
from omq.research.risk_native_bundle import inputs, native_plan, policy_for
from omq.strategies.cash_risk_optimization import CashPolicyInfeasible
from scripts.run_conditional_policy import EPISODES
from scripts.run_regime_mapping import Accounting, Job

type Scalar = str | float | int | bool | None


@dataclass(frozen=True)
class NativeReplay:
    metrics: dict[str, Scalar]
    episodes: list[dict[str, Scalar]]
    monthly_logs: dict[str, float]
    policy_diagnostics: list[dict[str, str | int | float]]


def initialize_native() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    _ = execution_markets()
    _ = inputs()


def replay_native(job: Job) -> NativeReplay:
    metrics: dict[str, Scalar] = {
        "cohort": job.cohort, "candidate": job.candidate, "horizon": job.window.horizon,
        "first": job.window.first, "last": job.window.last, "accounting": job.accounting.value,
        "status": "complete", "failure": "",
    }
    plan = native_plan(job)
    policy = policy_for(job.candidate, plan)
    try:
        result = run_native_dca(execution_markets()[job.cohort], plan, policy_factory=lambda: policy)
    except (CashPolicyInfeasible, NativeLedgerError) as error:
        metrics.update({
            "status": "policy_infeasible" if isinstance(error, CashPolicyInfeasible) else "execution_failure",
            "failure": str(error), "xirr": None, "vol": None, "mdd": None, "cvar95": None,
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
        "average_nav_krw": result.average_nav_krw,
        "annual_sale_to_nav": result.rebalance_sale_proceeds_krw / result.average_nav_krw / (result.contributions / 12),
        "mean_security_weight": float(holdings.sum(axis=1).mean()),
        "mean_krw_cash_weight": float(result.daily_cash.krw_weight.mean()),
        "mean_spendable_usd_weight": float(result.daily_cash.usd_weight.mean()),
        "max_krw_cash_weight": float(result.daily_cash.krw_weight.max()),
        "fx_cost_krw": sum(event.fee_krw for event in result.executions),
        "mean_krw_cash_weight_at_decision": float(np.mean([d.snapshot.krw_weight for d in result.decisions])),
        "decisions": len(result.decisions),
    })
    trace = job.window.horizon == "full" and job.accounting == Accounting.TAXED
    monthly: dict[str, float] = {}
    episodes: list[dict[str, Scalar]] = []
    if trace:
        series = result.daily_twr_krw
        dates = pd.DatetimeIndex(series.index).tz_convert("America/New_York")
        logs = pd.Series(np.log1p(series.to_numpy(dtype=float)), index=dates.tz_localize(None).to_period("M"))
        monthly = {str(month): float(value) for month, value in logs.groupby(level=0).sum().items()}
        for name, (first, last) in EPISODES.items():
            if int(job.window.first[:4]) > first:
                continue
            daily = series.loc[(dates.year >= first) & (dates.year <= last)].to_numpy(dtype=float)
            wealth = np.r_[1.0, np.cumprod(1 + daily)]
            episodes.append({
                "cohort": job.cohort, "candidate": job.candidate, "episode": name,
                "sessions": len(daily), "twr_krw": float(wealth[-1] - 1),
                "mdd": float((wealth / np.maximum.accumulate(wealth) - 1).min()),
            })
    from omq.strategies.cash_risk_policies import StateAwarePolicy
    diagnostics = policy.diagnostics if trace and isinstance(policy, StateAwarePolicy) else []
    return NativeReplay(metrics, episodes, monthly, diagnostics)
