"""Execute F1/F2, every rolling window, and full-cohort retail sensitivities."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import pandas as pd

from omq.research.retail_replay import NAMES, RetailJob, Sensitivity, initialize_retail, replay_retail
from omq.research.risk_native_bundle import LOCAL, ROOT
from omq.research.risk_native_replay import NativeReplay
from scripts.run_regime_mapping import Accounting, evaluation_windows, judge

OUT = ROOT / "research/risk_lab"


def jobs_for_retail(full_only: bool) -> list[RetailJob]:
    names = ("SPY", "QQQ", *NAMES)
    windows = evaluation_windows("2008-06-01")
    jobs = [RetailJob(name, window) for window in (windows[:1] if full_only else windows) for name in names]
    jobs.extend(RetailJob(name, windows[0], mode) for mode in (Accounting.GROSS, Accounting.COSTED) for name in names)
    sensitivities: tuple[Sensitivity, ...] = ("whole10", "cost30bps")
    jobs.extend(
        RetailJob(name, windows[0], mode, sensitivity)
        for sensitivity in sensitivities for mode in Accounting for name in names
    )
    return jobs


def fingerprint() -> str:
    paths = sorted((ROOT / "src/omq/engine").glob("*.py"))
    paths += sorted((ROOT / "src/omq/research").glob("retail_*.py"))
    paths += [
        ROOT / "src/omq/strategies/retail_allocations.py",
        ROOT / "src/omq/research/risk_native_bundle.py",
        ROOT / "src/omq/research/risk_native_replay.py",
        ROOT / "scripts/run_retail_risk_program.py",
        ROOT / "scripts/run_regime_mapping.py", ROOT / "src/omq/data/panel.py",
        LOCAL / "retail_program/retail_schedules.json", ROOT / "uv.lock",
    ]
    paths += [ROOT / f"data/raw/{name}" for name in (
        "retail_universe_daily.parquet", "retail_universe_distributions.parquet",
        "retail_universe_symbols.json", "fx_gbp_daily.parquet",
    )]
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
    jobs = jobs_for_retail(args.full_only)
    digest = fingerprint()
    cache = LOCAL / f"retail_replay_{digest[:16]}.jsonl"
    completed: dict[str, NativeReplay] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            entry = json.loads(line)
            completed[entry["key"]] = NativeReplay(**entry["result"])
    keys = [json.dumps(asdict(job), sort_keys=True) for job in jobs]
    pending = [(key, job) for key, job in zip(keys, jobs, strict=True) if key not in completed]
    print(f"RETAIL REPLAY jobs={len(jobs)} pending={len(pending)} digest={digest}", flush=True)
    with cache.open("a") as stream, ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_retail,
    ) as pool:
        results = pool.map(replay_retail, [job for _, job in pending])
        for i, ((key, job), result) in enumerate(zip(pending, results, strict=True)):
            completed[key] = result
            stream.write(json.dumps({"key": key, "result": asdict(result)}, allow_nan=False) + "\n")
            stream.flush()
            if i % 25 == 0 or result.metrics["status"] != "complete":
                print(f"RETAIL REPLAY completed={i + 1}/{len(pending)} {job.candidate} {result.metrics['status']}", flush=True)
    outcomes = [completed[key] for key in keys]
    raw = pd.DataFrame([result.metrics for result in outcomes])
    table = pd.concat([judge(part) for _, part in raw.groupby("sensitivity")], ignore_index=True)
    table.loc[table.horizon == "full"].to_csv(OUT / "retail_full_period.csv", index=False)
    table.loc[table.status != "complete"].to_csv(OUT / "retail_failures.csv", index=False)
    if not args.full_only:
        rolling = table.loc[table.horizon != "full"]
        rolling.to_csv(OUT / "retail_rolling_windows.csv", index=False)
        rolling.groupby(["candidate", "horizon"]).agg(
            windows=("strict", "size"), strict_count=("strict", "sum"),
            complete_count=("status", lambda values: int(values.eq("complete").sum())),
            return_pass_rate=("beats_qqq", "mean"), vol_pass_rate=("vol_ok", "mean"),
            mdd_pass_rate=("mdd_ok", "mean"), cvar_pass_rate=("cvar_ok", "mean"),
            median_xirr_gap_pp=("xirr_gap_pp", "median"),
        ).reset_index().to_csv(OUT / "retail_rolling_summary.csv", index=False)
    pd.DataFrame([episode for result in outcomes for episode in result.episodes]).to_csv(
        OUT / "retail_crisis_paths.csv", index=False,
    )
    (LOCAL / "retail_replay_manifest.json").write_text(json.dumps({
        "digest": digest, "cache": cache.name, "jobs": len(jobs), "full_only": args.full_only,
    }, indent=2) + "\n")
    print(f"RETAIL REPLAY COMPLETE jobs={len(jobs)} failures={int(table.status.ne('complete').sum())}", flush=True)
    if table.status.ne("complete").any():
        raise RuntimeError("Retail execution failed; inspect the saved retail_failures.csv")


if __name__ == "__main__":
    main()
