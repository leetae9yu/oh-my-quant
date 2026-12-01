"""Run frozen policy jobs with at most two resource-governed local workers."""

import argparse
import fcntl
import json
import os
import resource
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

import pandas as pd

from omq.research.adaptive_aggregate import account_names
from omq.research.adaptive_contextual import CONTEXTS
from omq.research.adaptive_registry import MARKET_MODELS
from omq.research.adaptive_replay import replay_fingerprint
from omq.research.adaptive_signal_io import preparation_fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/adaptive_models"


@dataclass(slots=True)
class ActiveRun:
    name: str
    process: subprocess.Popen[bytes]
    log: BinaryIO
    started: float
    core: int
    paused: bool = False


def cpu_counters() -> tuple[int, int]:
    # Linux guest times are already included in user/nice; do not count twice.
    values = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    return sum(values), values[3]


def available_mib() -> float:
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(fields["MemAvailable"].split()[0]) / 1024


def resource_action(busy: float, memory_mib: float, low_samples: int) -> str:
    if busy >= 85 or memory_mib < 2048:
        return "pause"
    if busy < 50 and memory_mib >= 2560 and low_samples >= 5:
        return "resume"
    return "hold"


def next_signal(pending: list[str], completed: set[str]) -> str | None:
    dependencies = {"P12": {"P01", "P08", "P13", "P19"}, "P14": {"P02"}}
    return next((name for name in pending if dependencies.get(name, set()) <= completed), None)


def child_limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))


def change_state(run: ActiveRun, *, paused: bool) -> None:
    if run.process.poll() is not None:
        return
    try:
        os.killpg(run.process.pid, signal.SIGSTOP if paused else signal.SIGCONT)
    except ProcessLookupError:
        return
    run.paused = paused
    print(f"ADAPTIVE_CAMPAIGN {'PAUSE' if paused else 'RESUME'} policy={run.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--stage", choices=("signals", "accounts"), default="accounts")
    _ = parser.add_argument("--scope", choices=("full", "rolling", "all"), default="full")
    _ = parser.add_argument("--policies", choices=account_names(), nargs="+")
    _ = parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    scope, workers = cast(str, args.scope), cast(int, args.workers)
    stage = cast(str, args.stage)
    selected = cast(list[str] | None, args.policies)
    if stage == "signals" and (selected is not None or scope != "full"):
        parser.error("Signal preparation always covers the registered dependency graph")
    pending = list(MARKET_MODELS) if stage == "signals" else list(selected or account_names())
    if stage == "accounts" and scope == "rolling":
        pending = [name for name in pending if name.rsplit("_", 1)[0] not in CONTEXTS]
    fingerprint_function = preparation_fingerprint if stage == "signals" else replay_fingerprint
    fingerprint = fingerprint_function(ROOT)
    directory = OUTPUT / "campaigns" / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        POLARS_MAX_THREADS="1", ARROW_DEFAULT_MEMORY_POOL="system", MALLOC_ARENA_MAX="2",
    )
    manifest = {
        "fingerprint": fingerprint, "stage": stage, "scope": scope, "policies": pending.copy(),
        "started_at_kst": str(pd.Timestamp.now(tz="Asia/Seoul")), "workers": workers,
    }
    active: list[ActiveRun] = []
    completed: set[str] = set()
    previous = cpu_counters()
    low_samples, finished = 0, 0
    busy = 100.0  # Require observed resource headroom before the first launch.
    with (OUTPUT / "campaign.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _ = (directory / f"{stage}_{scope}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"ADAPTIVE_CAMPAIGN START jobs={len(pending)} stage={stage} scope={scope} fingerprint={fingerprint}", flush=True)
        try:
            while pending or active:
                current = cpu_counters()
                total, idle = current[0] - previous[0], current[1] - previous[1]
                if total > 0:
                    busy = 100 * (1 - idle / total)
                previous = current
                memory = available_mib()
                low_samples = low_samples + 1 if busy < 50 and memory >= 2560 else 0
                for run in tuple(active):
                    code = run.process.poll()
                    if code is None:
                        continue
                    run.log.close()
                    active.remove(run)
                    if code != 0:
                        raise RuntimeError(f"{run.name} exited{code}; inspect {directory}/{stage}_{scope}_{run.name}.log")
                    finished += 1
                    completed.add(run.name)
                    print(f"ADAPTIVE_CAMPAIGN DONE policy={run.name} finished={finished} elapsed_s={time.monotonic() - run.started:.3f}", flush=True)
                action = resource_action(busy, memory, low_samples)
                running = [run for run in active if not run.paused]
                stopped = [run for run in active if run.paused]
                candidate = next_signal(pending, completed) if stage == "signals" else next(iter(pending), None)
                if action == "pause" and running:
                    change_state(running[-1], paused=True)
                    low_samples = 0
                elif action == "resume" and stopped:
                    change_state(stopped[0], paused=False)
                    low_samples = 0
                elif (
                    candidate is not None and len(active) < workers and not stopped
                    and busy < (70 if not active else 50) and memory >= 2560
                ):
                    if fingerprint_function(ROOT) != fingerprint:
                        raise RuntimeError("Frozen replay source changed during campaign")
                    name = candidate
                    pending.remove(name)
                    core = next(index for index in range(workers) if all(run.core != index for run in active))
                    log = (directory / f"{stage}_{scope}_{name}.log").open("ab")
                    command = ["taskset", "-c", str(core), "uv", "run", "python", "-m"]
                    command += (["scripts.prepare_adaptive_signals", name] if stage == "signals" else
                                ["scripts.run_adaptive_accounts", name, "--scope", scope])
                    process = subprocess.Popen(
                        command,
                        cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, preexec_fn=child_limits,
                    )
                    active.append(ActiveRun(name, process, log, time.monotonic(), core))
                    print(f"ADAPTIVE_CAMPAIGN LAUNCH policy={name} core={core} busy={busy:.1f} available_mib={memory:.0f}", flush=True)
                # This monitored production controller samples resource counters;
                # tests exercise its pure state decisions without timing sleeps.
                time.sleep(1)
        finally:
            for run in active:
                if run.paused:
                    change_state(run, paused=False)
                if run.process.poll() is None:
                    try:
                        os.killpg(run.process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        _ = run.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(run.process.pid, signal.SIGKILL)
                        _ = run.process.wait()
                run.log.close()
    print(f"ADAPTIVE_CAMPAIGN COMPLETE jobs={finished} stage={stage} scope={scope} fingerprint={fingerprint}", flush=True)


if __name__ == "__main__":
    main()
