"""Develop the H5 glide path: sensitivity grid, hedge sleeves, harvesting, rolling.

Usage: uv run python -m scripts.check_glide_development OUT_DIR
Writes grid.csv (full cohorts) and rolling.csv (10/15-year windows). The
glide clock restarts at every window's first deposit, as a new investor
would. All results are retrospective in-sample screens.
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd

from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, run_portfolio_dca,
)
from omq.strategies.hedge_routing import glide_schedule, hedge_trend_schedule
from scripts.run_portfolio_backtests import MARKETS, etf_frame
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market
from scripts.run_taxed_dotcom_benchmarks import total as estimated_total

LAST = pd.Timestamp("2025-12-01")
HEDGES = ("GLD", "TLT", "BIL")
START_CORES = (0.2, 0.3, 0.4, 0.5, 0.6)
RAMP_YEARS = (5.0, 7.5, 10.0, 12.5, 15.0)
COHORTS: dict[str, tuple[str, PortfolioMarket]] = {
    "estimated_2000": ("2000-01-01", estimated_market),
    "actual_2007": ("2007-06-01", MARKETS["after_tax_real_etf"]),
}
Job = tuple[str, str, str, str, float, float, str, str, bool]


def _hedge_months(cohort: str, first: str, last: str) -> dict[str, dict[str, float]]:
    total = estimated_total if cohort == "estimated_2000" else etf_frame("ret")
    trend = hedge_trend_schedule(total, first, last)
    return {
        key: {t: w / (1 - weights["QQQ"]) for t, w in weights.items() if t != "QQQ"}
        for key, weights in trend.items()
    }


def _plan(job: Job) -> PortfolioPlan:
    cohort, first, last, sleeve, core, years, mode, benchmark, harvest = job
    base = PortfolioPlan(
        {"QQQ": 1.0}, first, last, monthly_krw=500_000,
        transaction_cost=0.001, fx_spread=0.001, harvest_exemption=harvest,
    )
    if benchmark:
        return replace(base, weights={benchmark: 1.0})
    hedges = _hedge_months(cohort, first, last) if sleeve == "trend" else None
    schedule = glide_schedule(first, last, core, years, hedges)
    plan = replace(base, weights=schedule[f"{pd.Timestamp(first):%Y-%m}"],
                   monthly_weights=schedule)
    if mode == "hedgesell":
        plan = replace(plan, rebalance="sell_rebalance", sellable=HEDGES)
    return plan


def _run(job: Job) -> tuple[Job, tuple[float, float, float, float]]:
    result = run_portfolio_dca(COHORTS[job[0]][1], _plan(job))
    return job, (result.xirr, result.vol, result.mdd, result.cvar95)


def _variants() -> list[tuple[str, float, float, str, bool]]:
    grid = [
        ("gold_bil", core, years, mode, False)
        for core in START_CORES for years in RAMP_YEARS
        for mode in ("buyonly", "hedgesell")
    ]
    extra = [
        (sleeve, 0.4, 10.0, mode, harvest)
        for sleeve in ("gold_bil", "trend") for mode in ("buyonly", "hedgesell")
        for harvest in (False, True) if (sleeve, harvest) != ("gold_bil", False)
    ]
    return grid + extra


def _windows(cohort: str) -> list[tuple[str, str, str]]:
    first = pd.Timestamp(COHORTS[cohort][0])
    out = [("full", str(first.date()), str(LAST.date()))]
    for years in (10, 15):
        last_start = LAST - pd.DateOffset(months=12 * years - 1)
        for start in pd.date_range(first, last_start, freq="MS"):
            end = start + pd.DateOffset(months=12 * years - 1)
            out.append((f"{years}y", str(start.date()), str(end.date())))
    return out


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    rolling_variants = {
        ("gold_bil", 0.4, 10.0, "buyonly", False),
        ("gold_bil", 0.4, 10.0, "hedgesell", False),
        ("trend", 0.4, 10.0, "hedgesell", True),
    }
    jobs: list[Job] = []
    for cohort in COHORTS:
        for horizon, first, last in _windows(cohort):
            for benchmark in ("SPY", "QQQ"):
                jobs.append((cohort, first, last, "", 0, 0, "", benchmark, False))
            for sleeve, core, years, mode, harvest in _variants():
                if horizon == "full" or (sleeve, core, years, mode, harvest) in rolling_variants:
                    jobs.append((cohort, first, last, sleeve, core, years, mode, "", harvest))
    # Two workers keep the shared 4-core host below the user's 95% CPU cap.
    with ProcessPoolExecutor(max_workers=2) as pool:
        metrics = dict(pool.map(_run, jobs, chunksize=16))

    header = (
        "cohort", "first", "last", "sleeve", "start_core", "ramp_years", "mode",
        "harvest", "xirr", "xirr_minus_qqq_pp", "vol", "mdd", "cvar95",
        "beats_qqq", "vol_below_spy", "mdd_above_spy", "cvar_above_spy",
        "gates_passed",
    )
    with (out_dir / "grid.csv").open("w", newline="") as grid_file, \
            (out_dir / "rolling.csv").open("w", newline="") as rolling_file:
        grid, rolling = csv.writer(grid_file), csv.writer(rolling_file)
        grid.writerow(header)
        rolling.writerow(("horizon", *header))
        for job, (xirr, vol, mdd, cvar) in metrics.items():
            cohort, first, last, sleeve, core, years, mode, benchmark, harvest = job
            if benchmark:
                continue
            spy = metrics[(cohort, first, last, "", 0, 0, "", "SPY", False)]
            qqq = metrics[(cohort, first, last, "", 0, 0, "", "QQQ", False)]
            gates = (xirr > qqq[0], vol < spy[1], mdd > spy[2], cvar > spy[3])
            row = (
                cohort, first[:7], last[:7], sleeve, core, years, mode, harvest,
                f"{xirr:.6f}", f"{100 * (xirr - qqq[0]):.3f}", f"{vol:.6f}",
                f"{mdd:.6f}", f"{cvar:.6f}", *gates, sum(gates),
            )
            months = 12 * (pd.Timestamp(last).year - pd.Timestamp(first).year) + (
                pd.Timestamp(last).month - pd.Timestamp(first).month
            ) + 1
            if first == COHORTS[cohort][0] and last == str(LAST.date()):
                grid.writerow(row)
            if months in (120, 180):
                rolling.writerow((f"{months // 12}y", *row))


if __name__ == "__main__":
    main()
