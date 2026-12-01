"""Replay the preregistered regime policies on ETF-based taxed markets.

Usage: uv run python -m scripts.run_regime_mapping [--full-only]
Run with taskset -c 0-1 and BLAS/OpenMP thread counts set to one.
"""

import hashlib
import json
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import TypedDict, assert_never

import pandas as pd

from omq.engine.portfolio_dca import PortfolioMarket, PortfolioPlan, run_portfolio_dca

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/regime_mapping"
OUT = ROOT / "research/regime_mapping"
LAST = "2025-12-01"
STARTS = {"estimated_2000": "2000-01-01", "actual_2007": "2007-06-01"}


class Accounting(StrEnum):
    GROSS = "gross"
    COSTED = "costed"
    TAXED = "taxed"


@dataclass(frozen=True, slots=True)
class Window:
    horizon: str
    first: str
    last: str


@dataclass(frozen=True, slots=True)
class Job:
    cohort: str
    candidate: str
    window: Window
    accounting: Accounting = Accounting.TAXED


def evaluation_windows(first: str) -> list[Window]:
    """Keep exact month counts and explicit horizon labels for overlapping windows."""
    windows = [Window("full", first, LAST)]
    for years in (10, 15):
        final_start = pd.Timestamp(LAST) - pd.DateOffset(months=12 * years - 1)
        for start in pd.date_range(first, final_start, freq="MS"):
            end = start + pd.DateOffset(months=12 * years - 1)
            windows.append(Window(f"{years}y", str(start.date()), str(end.date())))
    return windows


def plan_for(job: Job, schedule: dict[str, dict[str, float]] | None) -> PortfolioPlan:
    """One execution contract; accounting variants leave signals/target weights fixed."""
    base = PortfolioPlan(
        {job.candidate: 1.0} if schedule is None else schedule[job.window.first[:7]],
        job.window.first, job.window.last, monthly_krw=500_000,
        transaction_cost=0.001, fx_spread=0.005,
    )
    if schedule is not None:
        base = replace(base, monthly_weights=schedule, rebalance="sell_rebalance", sell_band=0.10)
    match job.accounting:
        case Accounting.GROSS:
            return replace(base, transaction_cost=0, fx_spread=0, capital_gains_rate=0,
                           us_dividend_withholding=0, korean_dividend_tax=False)
        case Accounting.COSTED:
            return replace(base, capital_gains_rate=0, us_dividend_withholding=0,
                           korean_dividend_tax=False)
        case Accounting.TAXED:
            return base
    assert_never(job.accounting)


def _schedules() -> dict[str, dict[str, dict[str, float]]]:
    with (LOCAL / "schedules.json").open() as handle:
        schedules: dict[str, dict[str, dict[str, float]]] = json.load(handle)
    combination = LOCAL / "combination_schedule.json"
    if combination.exists():
        with combination.open() as handle:
            extra: dict[str, dict[str, dict[str, float]]] = json.load(handle)
            schedules.update(extra)
    return schedules


def _initialize() -> None:
    # Each worker imports only the small ETF market, never the firm-level panel.
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    _ = markets()


@cache
def markets() -> dict[str, PortfolioMarket]:
    """Load the established real-ETF and estimated-distribution market builders."""
    from scripts.run_portfolio_backtests import MARKETS
    from scripts.run_taxed_dotcom_benchmarks import market

    return {"estimated_2000": market, "actual_2007": MARKETS["after_tax_real_etf"]}


Scalar = str | float | int | bool


class CacheEntry(TypedDict):
    key: str
    result: dict[str, Scalar]


def _run(job: Job) -> dict[str, Scalar]:
    schedules = _schedules()
    schedule = None if job.candidate in ("SPY", "QQQ") else schedules[job.candidate]
    result = run_portfolio_dca(markets()[job.cohort], plan_for(job, schedule))
    return {
        "cohort": job.cohort, "candidate": job.candidate, "horizon": job.window.horizon,
        "first": job.window.first, "last": job.window.last, "accounting": job.accounting.value,
        "diagnostic": job.candidate == "D0_hindsight", "xirr": result.xirr,
        "vol": result.vol, "mdd": result.mdd, "cvar95": result.cvar95,
        "twr_cagr": result.twr_cagr, "paid_krw": result.paid_krw,
        "terminal_krw": result.terminal_krw, "contributions": result.contributions,
        "sale_krw": result.rebalance_sale_proceeds_krw,
        "capital_tax_krw": result.capital_gains_tax_krw,
        "dividend_tax_krw": result.us_withheld_krw + result.korean_dividend_tax_krw,
    }


def _key(job: Job) -> str:
    return json.dumps(asdict(job), sort_keys=True)


def judge(table: pd.DataFrame) -> pd.DataFrame:
    """Join same-cohort/window/accounting benchmarks; preserve signed risk inequalities."""
    keys = ["cohort", "horizon", "first", "last", "accounting"]
    spy = table.loc[table["candidate"] == "SPY", keys + ["vol", "mdd", "cvar95"]]
    qqq = table.loc[table["candidate"] == "QQQ", keys + ["xirr"]]
    joined = table.merge(spy.rename(columns={m: f"spy_{m}" for m in ("vol", "mdd", "cvar95")}),
                         on=keys, validate="many_to_one").merge(
        qqq.rename(columns={"xirr": "qqq_xirr"}), on=keys, validate="many_to_one")
    joined["beats_qqq"] = joined["xirr"] > joined["qqq_xirr"]
    joined["vol_ok"] = joined["vol"] < joined["spy_vol"]
    joined["mdd_ok"] = joined["mdd"] > joined["spy_mdd"]
    joined["cvar_ok"] = joined["cvar95"] > joined["spy_cvar95"]
    joined["strict"] = joined[["beats_qqq", "vol_ok", "mdd_ok", "cvar_ok"]].all(axis=1)
    joined["xirr_gap_pp"] = 100 * (joined["xirr"] - joined["qqq_xirr"])
    return joined


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    schedules = _schedules()
    jobs: list[Job] = []
    for cohort, first in STARTS.items():
        windows = evaluation_windows(first)
        if "--full-only" in sys.argv:
            windows = windows[:1]
        for window in windows:
            jobs.extend(Job(cohort, name, window) for name in ("SPY", "QQQ", *schedules))
        for mode in (Accounting.GROSS, Accounting.COSTED):
            jobs.extend(Job(cohort, name, windows[0], mode)
                        for name in ("SPY", "QQQ", "H0_hard", "H1_soft"))
    sources = [
        LOCAL / "schedules.json", Path(__file__),
        ROOT / "src/omq/engine/portfolio_dca.py", ROOT / "src/omq/engine/financial_income.py",
        ROOT / "src/omq/engine/taxed_dca.py", ROOT / "src/omq/engine/dca.py",
        ROOT / "src/omq/data/synthetic_distributions.py",
        ROOT / "src/omq/data/panel.py",
        ROOT / "scripts/run_taxed_dotcom_benchmarks.py", ROOT / "scripts/run_portfolio_backtests.py",
        ROOT / "data/raw/crsp_etf_daily.parquet", ROOT / "data/raw/crsp_etf_distributions.parquet",
        ROOT / "data/raw/fx_gbp_daily.parquet", ROOT / "data/raw/treasury_yields.parquet",
        ROOT / "data/processed/returns_usd.parquet",
    ]
    combo = LOCAL / "combination_schedule.json"
    if combo.exists():
        sources.append(combo)
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.read_bytes())
    cache = LOCAL / f"replay_{digest.hexdigest()[:16]}.jsonl"
    done: dict[str, dict[str, Scalar]] = {}
    if cache.exists():
        with cache.open() as handle:
            for line in handle:
                entry: CacheEntry = json.loads(line)
                done[entry["key"]] = entry["result"]
    pending = [job for job in jobs if _key(job) not in done]
    print(f"REPLAY jobs={len(jobs)} cached={len(jobs)-len(pending)} pending={len(pending)}", flush=True)
    with cache.open("a") as handle, ProcessPoolExecutor(max_workers=2, initializer=_initialize) as pool:
        for i, (job, result) in enumerate(zip(pending, pool.map(_run, pending, chunksize=1), strict=True)):
            done[_key(job)] = result
            _ = handle.write(json.dumps({"key": _key(job), "result": result}, allow_nan=False) + "\n")
            handle.flush()
            if i % 50 == 0:
                print(f"REPLAY completed={i+1}/{len(pending)}", flush=True)
    table = judge(pd.DataFrame([done[_key(job)] for job in jobs]))
    full = table[table["horizon"] == "full"]
    full.to_csv(OUT / "full_period.csv", index=False, float_format="%.8f")
    if "--full-only" not in sys.argv:
        rolling = table[table["horizon"] != "full"]
        rolling.to_csv(OUT / "rolling_windows.csv", index=False, float_format="%.8f")
        summary = rolling.groupby(["cohort", "horizon", "candidate"]).agg(
            windows=("strict", "size"), strict_count=("strict", "sum"),
            strict_rate=("strict", "mean"), return_pass_rate=("beats_qqq", "mean"),
            vol_pass_rate=("vol_ok", "mean"), mdd_pass_rate=("mdd_ok", "mean"),
            cvar_pass_rate=("cvar_ok", "mean"), median_xirr_gap_pp=("xirr_gap_pp", "median"),
        ).reset_index()
        summary.to_csv(OUT / "rolling_summary.csv", index=False, float_format="%.6f")
    print(full.loc[full["accounting"] == "taxed",
                   ["cohort", "candidate", "xirr", "vol", "mdd", "cvar95", "strict"]].to_string(index=False))
    print("REPLAY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
