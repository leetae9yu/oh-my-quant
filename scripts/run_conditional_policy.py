"""Replay preregistered policies after the A/C joint inference has completed.

Usage: uv run python -m scripts.run_conditional_policy
"""

import hashlib
import json
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import run_portfolio_dca
from omq.research.conditional_inputs import execution_markets, learning_daily
from omq.research.constrained_valuation import valuation_schedule
from omq.research.joint_crash import build_hysteresis_schedules
from omq.strategies.hedge_routing import fundings
from scripts.run_regime_mapping import Accounting, Job, Scalar, evaluation_windows, judge, plan_for

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/conditional_policy"
OUT = ROOT / "research/conditional_policy"
STARTS = {"estimated_2000": "2000-01-01", "actual_2007": "2007-06-01"}
EPISODES = {"dotcom": (2000, 2002), "gfc": (2008, 2009), "covid": (2020, 2020), "inflation": (2022, 2022)}


@dataclass(frozen=True, slots=True)
class ReplayOutput:
    metrics: dict[str, Scalar]
    episodes: list[dict[str, Scalar]]


def materialize_schedules() -> dict[str, dict[str, dict[str, float]]]:
    """Conditional stages cannot execute without both registered forecast decisions."""
    with (LOCAL / "stage_decisions.json").open() as handle:
        decisions: dict[str, bool] = json.load(handle)
    with (LOCAL / "b_schedules.json").open() as handle:
        schedules: dict[str, dict[str, dict[str, float]]] = json.load(handle)
    months = pd.period_range("2000-01", "2025-12", freq="M")
    if decisions["A"]:
        forecasts = pd.read_parquet(LOCAL / "a_forecasts.parquet")
        schedules.update(build_hysteresis_schedules(forecasts, months))
    if decisions["C"]:
        forecasts = pd.read_parquet(LOCAL / "c_forecasts.parquet")
        forecasts.index = pd.PeriodIndex(forecasts.pop("month"), freq="M")
        daily = learning_daily().returns["SPY"]
        funding = pd.Series(fundings("2000-01-01", "2025-12-01"), index=months.astype(str))
        for model in ("C0_unrestricted", "C1_constrained"):
            schedules[model] = valuation_schedule(forecasts[model], daily, funding)
    _ = (LOCAL / "execution_schedules.json").write_text(json.dumps(schedules, sort_keys=True) + "\n")
    return schedules


def _initialize() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    _ = execution_markets()


def _run(job: Job) -> ReplayOutput:
    with (LOCAL / "execution_schedules.json").open() as handle:
        schedules: dict[str, dict[str, dict[str, float]]] = json.load(handle)
    schedule = None if job.candidate in ("SPY", "QQQ") else schedules[job.candidate]
    result = run_portfolio_dca(execution_markets()[job.cohort], plan_for(job, schedule))
    metrics: dict[str, Scalar] = {
        "cohort": job.cohort, "candidate": job.candidate, "horizon": job.window.horizon,
        "first": job.window.first, "last": job.window.last, "accounting": job.accounting.value,
        "xirr": result.xirr, "vol": result.vol, "mdd": result.mdd, "cvar95": result.cvar95,
        "twr_cagr": result.twr_cagr, "paid_krw": result.paid_krw,
        "terminal_krw": result.terminal_krw, "contributions": result.contributions,
        "sale_krw": result.rebalance_sale_proceeds_krw,
        "capital_tax_krw": result.capital_gains_tax_krw,
        "dividend_tax_krw": result.us_withheld_krw + result.korean_dividend_tax_krw,
    }
    episodes: list[dict[str, Scalar]] = []
    if job.window.horizon == "full" and job.accounting == Accounting.TAXED:
        series = result.daily_twr_krw
        years = pd.DatetimeIndex(series.index).tz_convert("America/New_York").year
        for name, (first, last) in EPISODES.items():
            if int(job.window.first[:4]) > first:
                continue
            selected = series.loc[(years >= first) & (years <= last)].to_numpy(dtype=float)
            wealth = np.r_[1.0, np.cumprod(1 + selected)]
            episodes.append({
                "cohort": job.cohort, "candidate": job.candidate, "episode": name,
                "first_year": first, "last_year": last, "sessions": len(selected),
                "twr_krw": float(wealth[-1] - 1),
                "mdd": float((wealth / np.maximum.accumulate(wealth) - 1).min()),
            })
    return ReplayOutput(metrics, episodes)


def _job_key(job: Job) -> str:
    return json.dumps(asdict(job), sort_keys=True)


def main() -> None:
    schedules = materialize_schedules()
    jobs: list[Job] = []
    for cohort, first in STARTS.items():
        windows = evaluation_windows(first)
        for window in windows:
            jobs.extend(Job(cohort, name, window) for name in ("SPY", "QQQ", *schedules))
        for mode in (Accounting.GROSS, Accounting.COSTED):
            jobs.extend(Job(cohort, name, windows[0], mode)
                        for name in ("SPY", "QQQ", "B0_unconditional", "B1_conditional"))
    inputs = [
        LOCAL / "execution_schedules.json", Path(__file__),
        ROOT / "scripts/run_regime_mapping.py", ROOT / "scripts/run_portfolio_backtests.py",
        ROOT / "scripts/run_taxed_dotcom_benchmarks.py",
        ROOT / "src/omq/research/conditional_inputs.py",
        ROOT / "src/omq/data/panel.py", ROOT / "src/omq/data/synthetic_distributions.py",
    ]
    inputs.extend(sorted((ROOT / "src/omq/engine").glob("*.py")))
    inputs.extend(ROOT / f"data/raw/{name}.parquet" for name in (
        "crsp_etf_daily", "crsp_etf_distributions", "crsp_qld_daily",
        "crsp_qld_distributions", "fx_gbp_daily", "treasury_yields",
    ))
    inputs.append(ROOT / "data/processed/returns_usd.parquet")
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(path.read_bytes())
    cache = LOCAL / f"replay_{digest.hexdigest()[:16]}.jsonl"
    completed: dict[str, ReplayOutput] = {}
    if cache.exists():
        with cache.open() as handle:
            for line in handle:
                entry = json.loads(line)
                completed[entry["key"]] = ReplayOutput(**entry["result"])
    pending = [job for job in jobs if _job_key(job) not in completed]
    print(f"REPLAY jobs={len(jobs)} pending={len(pending)}", flush=True)
    with cache.open("a") as handle, ProcessPoolExecutor(max_workers=2, initializer=_initialize) as pool:
        for i, (job, result) in enumerate(zip(pending, pool.map(_run, pending), strict=True)):
            completed[_job_key(job)] = result
            _ = handle.write(json.dumps({"key": _job_key(job), "result": asdict(result)}, allow_nan=False) + "\n")
            handle.flush()
            if i % 100 == 0:
                print(f"REPLAY completed={i+1}/{len(pending)}", flush=True)
    outcomes = [completed[_job_key(job)] for job in jobs]
    table = judge(pd.DataFrame([outcome.metrics for outcome in outcomes]))
    OUT.mkdir(parents=True, exist_ok=True)
    table.loc[table["horizon"] == "full"].to_csv(OUT / "full_period.csv", index=False)
    rolling = table.loc[table["horizon"] != "full"]
    rolling.to_csv(OUT / "rolling_windows.csv", index=False)
    rolling.groupby(["cohort", "horizon", "candidate"]).agg(
        windows=("strict", "size"), strict_count=("strict", "sum"),
        return_pass_rate=("beats_qqq", "mean"), vol_pass_rate=("vol_ok", "mean"),
        mdd_pass_rate=("mdd_ok", "mean"), cvar_pass_rate=("cvar_ok", "mean"),
        median_xirr_gap_pp=("xirr_gap_pp", "median"),
    ).reset_index().to_csv(OUT / "rolling_summary.csv", index=False)
    pd.DataFrame([episode for outcome in outcomes for episode in outcome.episodes]).to_csv(
        OUT / "crisis_paths.csv", index=False,
    )
    print(table.loc[(table["horizon"] == "full") & (table["accounting"] == "taxed"),
                    ["cohort", "candidate", "xirr", "vol", "mdd", "cvar95", "strict"]].to_string(index=False))
    print("CONDITIONAL REPLAY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
