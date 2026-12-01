"""Run frozen E1-E3 annual equity-risk fits and aggregate diagnostics.

Usage:
uv run python scripts/run_equity_risk_models.py \
  [--panel-dir PATH] [--local-output PATH] [--public-output PATH] \
  [--first-year 2000] [--last-year 2025]

Row predictions remain under data/processed/risk_lab. Only aggregate CSV files
are written under research/risk_lab.
"""

from __future__ import annotations

import argparse
import os
import resource
from dataclasses import dataclass
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
PROCESS_MEMORY_LIMIT: Final = 3 * 1024**3


@dataclass(frozen=True, slots=True)
class CliArgs:
    """Parsed runner paths and inclusive target-year bounds."""

    panel_dir: Path
    local_output: Path
    public_output: Path
    first_year: int
    last_year: int


def parse_args() -> CliArgs:
    """Parse the exact runner interface without importing numeric libraries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=ROOT / "data/processed/risk_lab/equity_panel",
    )
    parser.add_argument(
        "--local-output",
        type=Path,
        default=ROOT / "data/processed/risk_lab/equity_risk_models",
    )
    parser.add_argument(
        "--public-output",
        type=Path,
        default=ROOT / "research/risk_lab",
    )
    parser.add_argument("--first-year", type=int, default=2000)
    parser.add_argument("--last-year", type=int, default=2025)
    raw = parser.parse_args()
    if not 2000 <= raw.first_year <= raw.last_year <= 2025:
        parser.error("year range must satisfy 2000 <= first <= last <= 2025")
    return CliArgs(
        panel_dir=raw.panel_dir,
        local_output=raw.local_output,
        public_output=raw.public_output,
        first_year=raw.first_year,
        last_year=raw.last_year,
    )


def enforce_process_limits() -> None:
    """Cap numeric threads, CPU affinity, and virtual address space."""
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ[variable] = "1"
    os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    if hasattr(os, "sched_getaffinity"):
        available = os.sched_getaffinity(0)
        if available:
            os.sched_setaffinity(0, {min(available)})
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    bounded_soft = (
        PROCESS_MEMORY_LIMIT
        if soft == resource.RLIM_INFINITY
        else min(soft, PROCESS_MEMORY_LIMIT)
    )
    resource.setrlimit(resource.RLIMIT_AS, (bounded_soft, hard))


def main() -> None:
    """Apply resource limits, then lazily import and execute the runner."""
    args = parse_args()
    enforce_process_limits()
    from omq.research.equity_risk_artifacts import ArtifactPaths
    from omq.research.equity_risk_runner import RunConfig, run_program

    states = run_program(
        RunConfig(
            root=ROOT,
            panel_dir=args.panel_dir,
            artifacts=ArtifactPaths(args.local_output, args.public_output),
            first_year=args.first_year,
            last_year=args.last_year,
        )
    )
    complete = sum(state.status == "complete" for state in states)
    skipped = sum(state.status == "skipped" for state in states)
    print(
        f"equity-risk runner complete: fitted={complete} "
        f"resumed={skipped} years={len(states)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
