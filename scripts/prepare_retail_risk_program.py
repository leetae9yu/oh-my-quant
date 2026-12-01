"""Prepare F1/F2 retail market arrays and causal schedules without replay.

Usage:
  taskset -c 0 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run python -m scripts.prepare_retail_risk_program
"""

import argparse
from pathlib import Path

from omq.research.retail_artifacts import prepare_retail_artifacts

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/processed/risk_lab/retail_program"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    _ = parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args()
    prepare_retail_artifacts(arguments.output, arguments.root)


if __name__ == "__main__":
    main()
