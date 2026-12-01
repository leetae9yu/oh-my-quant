"""Registered adaptive risk-budget diagnostics from private account traces.

The returned tables are aggregate reporting evidence. They do not alter a
policy, replay an account, or turn proxy budgets into risk guarantees.
"""

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict, cast

import numpy as np
import pandas as pd

from omq.research.adaptive_budget_math import (
    TOLERANCE, RiskDiagnosticError, budget_ratio, equity_equivalent,
    p20_budget, p20_risk, security_loss, wealth_floor,
)
from omq.research.adaptive_diagnostics import read_returns
from omq.research.adaptive_hedge_diagnostics import HedgeReportRow, hedge_covariance_rows
from omq.research.adaptive_signal_io import load_signals
from omq.research.adaptive_types import AdaptiveMarketBundle, Array, PreparedSignals

BUDGET_POLICIES: Final = frozenset(
    f"{prefix}{model}_{cadence}"
    for model, cadences in (("P14", "DWM"), ("P17", "DWM"), ("P20", "W"))
    for cadence in cadences
    for prefix in ("", "C_")
)


@dataclass(frozen=True, slots=True)
class DecisionTarget:
    at_kst: pd.Timestamp
    ready: bool
    final: Array
    wealth: float
    peak: float


@dataclass(frozen=True, slots=True)
class AccountTrace:
    weights: pd.DataFrame
    cash: pd.DataFrame
    returns: pd.Series
    decisions: tuple[DecisionTarget, ...]


class StoredDecision(TypedDict):
    at_kst: str
    ready: bool
    final: list[float]
    wealth: float
    peak: float


def _decision_positions(closes: pd.DatetimeIndex, at_kst: pd.Timestamp) -> tuple[int, int]:
    """Return strictly prior known close and strictly subsequent fill close."""
    origin = int(closes.searchsorted(at_kst, side="left")) - 1
    subsequent = int(closes.searchsorted(at_kst, side="right"))
    return origin, subsequent


def _read_decisions(path: Path) -> tuple[DecisionTarget, ...]:
    decisions: list[DecisionTarget] = []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            record = cast(StoredDecision, json.loads(line))
            decisions.append(DecisionTarget(
                pd.Timestamp(record["at_kst"]), bool(record["ready"]),
                np.asarray(record["final"], dtype=np.float64),
                record["wealth"], record["peak"],
            ))
    return tuple(decisions)


def _read_account(prefix: Path) -> AccountTrace:
    return AccountTrace(
        pd.read_parquet(prefix.with_suffix(".weights.parquet")),
        pd.read_parquet(prefix.with_suffix(".cash.parquet")),
        read_returns(prefix.with_suffix(".returns.csv")),
        _read_decisions(prefix.with_suffix(".policy.jsonl.gz")),
    )


def _post_fill(trace: AccountTrace, at_kst: pd.Timestamp) -> tuple[Array, "pd.Series[float]"] | None:
    index = pd.DatetimeIndex(trace.weights.index)
    position = int(index.searchsorted(at_kst, side="right"))
    if position == len(index):
        return None
    return (
        trace.weights.iloc[position].to_numpy(dtype=float),
        cast("pd.Series[float]", trace.cash.iloc[position]),
    )


def _summary_row(
    cohort: str, policy: str, measure: str, state: str, values: list[float],
    unavailable: int, *, budget: float | None, scope: str, interpretation: str,
) -> dict[str, str | int | float]:
    array = np.asarray(values, dtype=float)
    ratios = array / budget if budget is not None else np.full(len(array), np.nan)
    return {
        "cohort": cohort, "policy": policy, "measure": measure, "exposure_state": state,
        "observations": len(array), "unavailable_diagnostics": unavailable,
        "violations": int(np.sum(ratios > 1 + TOLERANCE)) if budget is not None else 0,
        "mean_value": float(array.mean()) if len(array) else float("nan"),
        "max_value": max(values) if values else float("nan"),
        "min_value": min(values) if values else float("nan"),
        "budget": float(budget) if budget is not None else float("nan"),
        "mean_budget_ratio": float(ratios.mean()) if len(ratios) else float("nan"),
        "max_budget_ratio": float(ratios.max()) if len(ratios) else float("nan"),
        "scope": scope, "interpretation": interpretation,
    }


def _budget_rows(
    bundle: AdaptiveMarketBundle, directory: Path, completed: pd.DataFrame,
    signals: dict[str, tuple[PreparedSignals, PreparedSignals]],
) -> list[dict[str, str | int | float]]:
    rows: list[dict[str, str | int | float]] = []
    for record in completed.itertuples(index=False):
        policy, cohort = str(record.policy), str(record.first)
        if policy not in BUDGET_POLICIES:
            continue
        prefix = directory / policy / f"{cohort}__{record.last}__taxed"
        trace = _read_account(prefix)
        ready = [decision for decision in trace.decisions if decision.ready]
        model = policy.removeprefix("C_").split("_", 1)[0]
        control = policy.startswith("C_")
        target_values: list[float] = []
        realized_values: list[float] = []
        target_missing = realized_missing = 0
        usd_weights: list[float] = []
        for decision in ready:
            origin, subsequent = _decision_positions(bundle.native.closes, decision.at_kst)
            post = _post_fill(trace, decision.at_kst)
            if origin < 0 or subsequent >= len(bundle.native.closes):
                target_missing += 1
                realized_missing += 1
                continue
            if model == "P14":
                lower = cast(Array, signals["P14"][0].forecasts["lower_bound"][origin])
                target = security_loss(decision.final[:-1], lower)
                realized = None if post is None else security_loss(post[0], lower)
                budget = .02
            elif model == "P17":
                cushion = .20 if control else max(0.0, 1 - .80 * decision.peak / decision.wealth)
                budget = 1.50 if control else min(1.50, 8 * cushion)
                target = equity_equivalent(decision.final[:-1])
                realized = None if post is None else equity_equivalent(post[0])
            else:
                signal = signals["P20"][int(control)]
                budget = p20_budget(bundle, origin)
                target = p20_risk(bundle, origin, decision.final[:-1], decision.final.item(-1), 0)
                if budget is not None and target is not None:
                    saved_risk = signal.forecasts["path_tail"].item(origin)
                    saved_budget = signal.forecasts["path_budget"].item(origin)
                    if not (
                        np.isclose(target, saved_risk, atol=TOLERANCE, rtol=TOLERANCE)
                        and np.isclose(budget, saved_budget, atol=TOLERANCE, rtol=TOLERANCE)
                    ):
                        raise RiskDiagnosticError(f"Saved P20 forecast mismatch: {policy}/{cohort}")
                if post is None:
                    realized = None
                else:
                    cash = post[1]
                    usd = cash["usd_weight"] + cash["receivable_weight"] + cash["pending_sales_weight"]
                    realized = p20_risk(bundle, origin, post[0], cash["krw_weight"], usd)
            if target is None or budget is None:
                target_missing += 1
            else:
                target_values.append(budget_ratio(target, budget))
            if realized is None or budget is None:
                realized_missing += 1
            else:
                realized_values.append(budget_ratio(realized, budget))
            if post is not None and model in ("P14", "P20"):
                cash = post[1]
                usd_weights.append(cash["usd_weight"] + cash["receivable_weight"] + cash["pending_sales_weight"])
        label = {
            "P14": "weighted_marginal_security_loss_ratio",
            "P17": "equity_equivalent_exposure_ratio",
            "P20": "historical_path_drawdown_ratio",
        }[model]
        scope = {
            "P14": "SECURITY-SLEEVE-ONLY",
            "P17": "ASPIRATIONAL-FLOOR-EXPOSURE",
            "P20": "HISTORICAL-PATH-DIAGNOSTIC",
        }[model]
        interpretation = {
            "P14": "Marginal lower-bound heuristic; not a joint quantile or full-portfolio bound.",
            "P17": "Nominal cushion budget; account mapping and price/settlement drift are separate.",
            "P20": (
                "Historical fixed-allocation paths; the control has no path-budget obligation."
                if control else
                "Historical fixed-allocation paths; not a guaranteed full-account MDD limit."
            ),
        }[model]
        rows.append(_summary_row(
            cohort, policy, label, "final_target", target_values, target_missing,
            budget=1, scope=scope, interpretation=interpretation,
        ))
        rows.append(_summary_row(
            cohort, policy, label, "post_fill", realized_values, realized_missing,
            budget=1, scope=scope, interpretation=interpretation,
        ))
        if model in ("P14", "P20"):
            rows.append(_summary_row(
                cohort, policy, "usd_fx_exposed_cash_weight", "post_fill",
                usd_weights, len(ready) - len(usd_weights), budget=None,
                scope="UNCOVERED-FX-SLEEVE" if model == "P14" else "CAUSAL-FX-PATH-SLEEVE",
                interpretation=(
                    "Free USD cash, receivables, and pending sales carry FX risk."
                    if model == "P14" else
                    "USD cash, receivables, and pending sales use causal learning FX returns."
                ),
            ))
        if model == "P17":
            breaches, lowest, ratios = wealth_floor(trace.returns.to_numpy(dtype=float))
            rows.append({
                **_summary_row(
                    cohort, policy, "unitized_wealth_to_high_water", "daily_account",
                    cast(list[float], ratios.tolist()), 0, budget=.80, scope="ASPIRATIONAL-FLOOR",
                    interpretation="Saved TWR path with initial wealth one; deposits are funding-neutral.",
                ),
                "violations": breaches, "min_value": lowest,
            })
    return rows


def _covariance_rows(
    bundle: AdaptiveMarketBundle, directory: Path, completed: pd.DataFrame,
    pair: tuple[PreparedSignals, PreparedSignals],
) -> list[HedgeReportRow]:
    rows: list[HedgeReportRow] = []
    p11 = completed[completed.policy.isin(("P11_W", "C_P11_W"))]
    for record in p11.itertuples(index=False):
        policy, cohort = str(record.policy), str(record.first)
        decisions = _read_decisions(directory / policy / f"{cohort}__{record.last}__taxed.policy.jsonl.gz")
        signal = pair[int(policy.startswith("C_"))]
        ready = [decision for decision in decisions if decision.ready]
        cohort_start = pd.Timestamp(f"{cohort}-01", tz="Asia/Seoul")
        origins = [
            (origin, decision.final)
            for decision in ready
            for origin, _ in [_decision_positions(bundle.native.closes, decision.at_kst)]
            if origin >= 0 and bundle.native.closes[origin] >= cohort_start
        ]
        for row in hedge_covariance_rows(signal, origins):
            rows.append({"cohort": cohort, "policy": policy, **row})
    return rows


def risk_diagnostics(
    bundle: AdaptiveMarketBundle, directory: Path, records: pd.DataFrame,
    signal_directory: Path, fingerprint: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return aggregate budget and P11 covariance diagnostics.

    Only completed full-sample taxed accounts are consumed. Detailed dates,
    account rows, and market rows remain private under ``data/``.
    """
    completed = records[
        records.full_sample & records.accounting.eq("taxed") & records.status.eq("complete")
    ].copy()
    signals = {
        model: load_signals(signal_directory, model, fingerprint)
        for model in ("P11", "P14", "P20")
    }
    budget = pd.DataFrame(_budget_rows(bundle, directory, completed, signals))
    covariance = pd.DataFrame(_covariance_rows(bundle, directory, completed, signals["P11"]))
    return budget, covariance
