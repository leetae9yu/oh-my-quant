"""Exercise the real new market and native APIs without fitting candidate models."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from omq.engine.native_constraints import NativeBuyRestriction, NativeMandatoryExit
from omq.engine.native_decisions import NativeDecision, NativeObservation, NativePlan, NativeSnapshot
from omq.engine.native_ledger import run_native_dca
from omq.research.adaptive_market import load_adaptive_market
from omq.research.adaptive_registry import Cadence, decision_dates

ROOT = Path(__file__).resolve().parents[1]


class ObservedQQQ:
    """Accumulate causal account observations for an independent wiring check."""

    def __init__(self) -> None:
        self.observations: list[NativeObservation] = []

    def __call__(self, snapshot: NativeSnapshot) -> NativeDecision:
        return NativeDecision({"QQQ": 1.0})

    def observe_close(self, observation: NativeObservation) -> None:
        self.observations.append(observation)


def main() -> None:
    bundle = load_adaptive_market()
    market = bundle.native
    exits = tuple(
        NativeMandatoryExit(event.ticker, event.known_at_kst, event.blocked_until_kst)
        for event in bundle.blackouts
    )
    restrictions = (NativeBuyRestriction("QLD", "QQQ"),)
    rows: list[dict[str, str | int | float | bool]] = []
    for first in ("2000-01-01", "2007-06-01"):
        for ticker in ("SPY", "QQQ"):
            start = perf_counter()
            result = run_native_dca(
                market, NativePlan(first, "2025-12-01", rebalance="buy_underweight", sell_band=0),
                policy_factory=lambda: lambda snapshot: NativeDecision({ticker: 1.0}),
                share_multipliers=bundle.share_multipliers,
                buy_restrictions=restrictions, mandatory_exits=exits,
            )
            rows.append({
                "first": first, "case": ticker, "xirr": result.xirr,
                "contributions": result.contributions, "terminal_krw": result.terminal_krw,
                "seconds": perf_counter() - start,
            })
    observed = ObservedQQQ()
    dates = decision_dates(market, Cadence.DAILY, "2007-06-01", "2025-12-01")
    start = perf_counter()
    daily = run_native_dca(
        market, NativePlan("2007-06-01", "2025-12-01", rebalance="buy_underweight", decision_dates=dates),
        policy_factory=lambda: observed, share_multipliers=bundle.share_multipliers,
        buy_restrictions=restrictions, mandatory_exits=exits,
    )
    measured = np.array([
        (current.nav_krw - current.external_flow_krw) / previous.nav_krw - 1
        for previous, current in zip(observed.observations[:-1], observed.observations[1:], strict=True)
    ])
    np.testing.assert_allclose(measured, daily.daily_twr_krw.to_numpy(), rtol=0, atol=1e-12)
    if daily.contributions != 223 or len(daily.decisions) != len(dates):
        raise RuntimeError("Daily decisions changed monthly funding or omitted a decision")
    rows.append({
        "case": "daily_observer", "contributions": daily.contributions,
        "decisions": len(dates), "observations": len(observed.observations),
        "seconds": perf_counter() - start,
    })
    corporate = run_native_dca(
        market, NativePlan("2016-08-01", "2016-10-01"),
        policy_factory=lambda: lambda snapshot: NativeDecision({"XLF": 1.0}),
        share_multipliers=bundle.share_multipliers, mandatory_exits=exits,
    )
    holdings = corporate.daily_weights
    assert holdings is not None
    ex_at = bundle.blackouts[0].ex_at_kst
    if holdings.loc[[ex_at], "XLF"].to_numpy(dtype=float).item() != 0:
        raise RuntimeError("The noncash distribution would have unsupported held shares")
    if not any(event.kind == "sell" and event.mandatory and event.ticker == "XLF" and event.shares > 0 for event in corporate.executions):
        raise RuntimeError("Corporate exit did not actually sell the diagnostic holding")
    rows.append({"case": "XLF_corporate_exit", "exdate_weight": 0.0, "contributions": corporate.contributions})
    limited = run_native_dca(
        market, NativePlan("2020-01-01", "2020-12-01"),
        policy_factory=lambda: lambda snapshot: NativeDecision({"QQQ": 0.5, "QLD": 0.5}),
        share_multipliers=bundle.share_multipliers, buy_restrictions=restrictions,
    )
    if any(event.kind == "buy" and event.ticker == "QLD" for event in limited.executions):
        raise RuntimeError("Small-capital diagnostic bought a restricted QLD share")
    mappings = sum(event.kind == "buy_restriction" and event.ticker == "QLD" for event in limited.executions)
    if mappings == 0:
        raise RuntimeError("Restriction diagnostic did not exercise a substituted purchase")
    rows.append({"case": "QLD_access", "mappings": mappings, "contributions": limited.contributions})
    path = ROOT / "data/processed/adaptive_models/execution_smoke.json"
    path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"ADAPTIVE EXECUTION SMOKE COMPLETE checks={len(rows)}", flush=True)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
