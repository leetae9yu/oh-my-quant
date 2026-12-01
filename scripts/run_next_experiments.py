"""Run all nine policies, both cohorts, rolling windows and accounting controls.

Usage: uv run python -m scripts.run_next_experiments [--full-only]
Constrain the process to cores 0-1 and BLAS/OMP to one thread.
"""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from typing import Final

import pandas as pd

from omq.research.next_replay import LOCAL, ROOT, ReplayOutput, initialize, load_schedules, replay
from scripts.run_regime_mapping import Accounting, Job, evaluation_windows, judge

OUT: Final = ROOT / "research/next_experiments"
STARTS: Final = {"estimated_2000": "2000-01-01", "actual_2007": "2007-06-01"}


def jobs_for(names: tuple[str, ...], full_only: bool) -> list[Job]:
    """Preserve every comparison arm under all three full-period accounting modes."""
    jobs: list[Job] = []
    for cohort, first in STARTS.items():
        windows = evaluation_windows(first)
        selected = windows[:1] if full_only else windows
        for window in selected:
            jobs.extend(Job(cohort, name, window) for name in names)
        for mode in (Accounting.GROSS, Accounting.COSTED):
            jobs.extend(Job(cohort, name, windows[0], mode) for name in names)
    return jobs


def fingerprint() -> str:
    """Hash all replay code and direct market inputs, never just a stale schedule."""
    paths = sorted((ROOT / "src/omq").rglob("*.py"))
    paths.extend(ROOT / f"scripts/{name}.py" for name in (
        "run_next_experiments", "run_regime_mapping", "run_conditional_policy",
        "run_portfolio_backtests", "run_taxed_dotcom_benchmarks",
    ))
    paths.extend(LOCAL / f"h{i}_schedules.json" for i in (1, 2, 3))
    paths.extend(ROOT / f"data/raw/{name}.parquet" for name in (
        "crsp_etf_daily", "crsp_etf_distributions", "crsp_qld_daily",
        "crsp_qld_distributions", "fx_gbp_daily", "treasury_yields",
    ))
    paths.append(ROOT / "data/processed/returns_usd.parquet")
    paths.append(ROOT / "uv.lock")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def job_key(job: Job) -> str:
    return json.dumps(asdict(job), sort_keys=True)


def main() -> None:
    full_only = "--full-only" in sys.argv[1:]
    if set(sys.argv[1:]) - {"--full-only"}:
        raise SystemExit("Supported option: --full-only")
    schedules = load_schedules(LOCAL)
    jobs = jobs_for(("SPY", "QQQ", *schedules), full_only)
    digest = fingerprint()
    cache = LOCAL / f"replay_{digest[:16]}.jsonl"
    completed: dict[str, ReplayOutput] = {}
    if cache.exists():
        with cache.open() as handle:
            for line in handle:
                entry = json.loads(line)
                completed[entry["key"]] = ReplayOutput(**entry["result"])
    pending = [job for job in jobs if job_key(job) not in completed]
    print(f"NEXT REPLAY jobs={len(jobs)} pending={len(pending)} digest={digest}", flush=True)
    with cache.open("a") as handle, ProcessPoolExecutor(max_workers=2, initializer=initialize) as pool:
        for i, (job, result) in enumerate(zip(pending, pool.map(replay, pending), strict=True)):
            completed[job_key(job)] = result
            _ = handle.write(json.dumps({"key": job_key(job), "result": asdict(result)}, allow_nan=False) + "\n")
            handle.flush()
            if i % 100 == 0:
                print(f"NEXT REPLAY completed={i+1}/{len(pending)}", flush=True)
    outcomes = [completed[job_key(job)] for job in jobs]
    table = judge(pd.DataFrame([outcome.metrics for outcome in outcomes]))
    OUT.mkdir(parents=True, exist_ok=True)
    table.loc[table.horizon == "full"].to_csv(OUT / "full_period.csv", index=False)
    if not full_only:
        rolling = table.loc[table.horizon != "full"]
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
    with (LOCAL / "replay_manifest.json").open("w") as handle:
        json.dump({"digest": digest, "cache": cache.name, "jobs": len(jobs), "full_only": full_only}, handle)
    print(table.loc[(table.horizon == "full") & (table.accounting == "taxed"),
                    ["cohort", "candidate", "xirr", "vol", "mdd", "cvar95", "strict"]].to_string(index=False))
    print("NEXT REPLAY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
