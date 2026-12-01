"""Replay every registered A-D policy with matched native SPY/QQQ accounts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import pandas as pd

from omq.research.risk_native_bundle import CASH_NAMES, LOCAL, ROOT, inputs
from omq.research.risk_native_replay import NativeReplay, initialize_native, replay_native
from scripts.run_next_experiments import job_key, jobs_for
from scripts.run_regime_mapping import judge

OUT = ROOT / "research/risk_lab"


def fingerprint() -> str:
    paths = sorted((ROOT / "src/omq/engine").glob("*.py"))
    paths += [
        ROOT / f"src/omq/{relative}" for relative in (
            "research/conditional_inputs.py", "research/cash_risk_inputs.py",
            "research/risk_native_bundle.py", "research/risk_native_replay.py",
            "strategies/cash_risk_policies.py", "strategies/cash_state_costs.py",
            "strategies/cash_risk_optimization.py", "data/panel.py",
            "data/synthetic_distributions.py",
        )
    ]
    paths += [ROOT / f"scripts/{name}.py" for name in (
        "run_risk_native_program", "run_next_experiments", "run_regime_mapping",
        "run_conditional_policy", "run_portfolio_backtests", "run_taxed_dotcom_benchmarks",
    )]
    paths += [LOCAL / name for name in ("allocation_schedules.json", "cash_forecasts.npz", "fx_conversion_rule.json")]
    paths += [ROOT / f"data/raw/{name}.parquet" for name in (
        "crsp_etf_daily", "crsp_etf_distributions", "crsp_qld_daily",
        "crsp_qld_distributions", "fx_gbp_daily", "treasury_yields",
    )]
    paths += [ROOT / "data/processed/returns_usd.parquet", ROOT / "uv.lock"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    names = ("SPY", "QQQ", *inputs().schedules, *CASH_NAMES)
    jobs = jobs_for(names, args.full_only)
    digest = fingerprint()
    cache = LOCAL / f"native_replay_{digest[:16]}.jsonl"
    completed: dict[str, NativeReplay] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            entry = json.loads(line)
            completed[entry["key"]] = NativeReplay(**entry["result"])
    pending = [job for job in jobs if job_key(job) not in completed]
    print(f"NATIVE REPLAY jobs={len(jobs)} pending={len(pending)} digest={digest}", flush=True)
    with cache.open("a") as stream, ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_native,
    ) as pool:
        for i, (job, result) in enumerate(zip(pending, pool.map(replay_native, pending), strict=True)):
            completed[job_key(job)] = result
            stream.write(json.dumps({"key": job_key(job), "result": asdict(result)}, allow_nan=False) + "\n")
            stream.flush()
            if i % 25 == 0 or result.metrics["status"] != "complete":
                print(f"NATIVE REPLAY completed={i + 1}/{len(pending)} {job.candidate} {result.metrics['status']}", flush=True)
    outcomes = [completed[job_key(job)] for job in jobs]
    table = judge(pd.DataFrame([result.metrics for result in outcomes]))
    OUT.mkdir(parents=True, exist_ok=True)
    table.loc[table.horizon == "full"].to_csv(OUT / "native_full_period.csv", index=False)
    table.loc[table.status != "complete"].to_csv(OUT / "native_failures.csv", index=False)
    if not args.full_only:
        rolling = table.loc[table.horizon != "full"]
        rolling.to_csv(OUT / "native_rolling_windows.csv", index=False)
        rolling.groupby(["cohort", "horizon", "candidate"]).agg(
            windows=("strict", "size"), strict_count=("strict", "sum"),
            complete_count=("status", lambda values: int(values.eq("complete").sum())),
            return_pass_rate=("beats_qqq", "mean"), vol_pass_rate=("vol_ok", "mean"),
            mdd_pass_rate=("mdd_ok", "mean"), cvar_pass_rate=("cvar_ok", "mean"),
            median_xirr_gap_pp=("xirr_gap_pp", "median"),
        ).reset_index().to_csv(OUT / "native_rolling_summary.csv", index=False)
    pd.DataFrame([episode for result in outcomes for episode in result.episodes]).to_csv(
        OUT / "native_crisis_paths.csv", index=False,
    )
    (LOCAL / "native_replay_manifest.json").write_text(json.dumps({
        "digest": digest, "cache": cache.name, "jobs": len(jobs), "full_only": args.full_only,
    }, indent=2) + "\n")
    print(f"NATIVE REPLAY COMPLETE jobs={len(jobs)} failures={int(table.status.ne('complete').sum())}", flush=True)


if __name__ == "__main__":
    main()
