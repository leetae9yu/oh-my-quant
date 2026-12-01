"""Prepare frozen four-regime monthly schedules.

Usage: uv run python -m scripts.prepare_regime_mapping [--force]
Writes only ignored local artifacts under data/processed/regime_mapping/.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from omq.models.factors import viterbi
from omq.strategies.four_regime import (
    ScheduleRange,
    candidate_schedules,
    fit_frozen_model,
    weekly_factors,
)
from scripts.run_routing_multi import daily_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "regime_mapping"
SPEC = ROOT / "research" / "regime_mapping" / "README.md"
INPUTS = {
    "long_history": ROOT / "data" / "raw" / "long_history.parquet",
    "treasury_yields": ROOT / "data" / "raw" / "treasury_yields.parquet",
    "lbma_gold_pm": ROOT / "data" / "raw" / "lbma_gold_pm.parquet",
}
CODE = {
    "preparer": Path(__file__),
    "strategy": ROOT / "src" / "omq" / "strategies" / "four_regime.py",
    "hmm": ROOT / "src" / "omq" / "models" / "factors.py",
    "daily_inputs": ROOT / "scripts" / "run_routing_multi.py",
    "session_timestamps": ROOT / "src" / "omq" / "data" / "panel.py",
    "funding_calendar": ROOT / "src" / "omq" / "strategies" / "hedge_routing.py",
}
RANGE = ScheduleRange()
CANDIDATES = (
    "H0_hard", "H1_soft", "H2_rates", "H3_confirm",
    "H4_trend", "D0_hindsight", "STATIC",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key() -> dict[str, str | dict[str, str]]:
    """Hash every raw input plus the binding spec and implementation."""
    return {
        "format": "regime-mapping-v1",
        "first_month": RANGE.first[:7],
        "last_month": RANGE.last[:7],
        "candidates": ",".join(CANDIDATES),
        "spec_sha256": file_sha256(SPEC),
        "inputs": {name: file_sha256(path) for name, path in INPUTS.items()},
        "code": {name: file_sha256(path) for name, path in CODE.items()},
    }


def cache_matches(key: dict[str, str | dict[str, str]]) -> bool:
    schedules = OUT / "schedules.json"
    metadata = OUT / "metadata.json"
    model = OUT / "model.npz"
    saved_key = OUT / "cache_key.json"
    if not (
        schedules.is_file() and metadata.is_file() and model.is_file()
        and saved_key.is_file()
    ):
        return False
    try:
        return saved_key.read_text() == json.dumps(key, sort_keys=True)
    except OSError:
        return False


def prepare(*, force: bool = False) -> bool:
    """Write artifacts and return True when an exact cache match was reused."""
    key = cache_key()
    if not force and cache_matches(key):
        print(f"reused matching regime mapping cache: {OUT}")
        return True

    daily = daily_inputs()
    weekly, week_ends = weekly_factors(daily)
    frozen = fit_frozen_model(weekly, week_ends)
    schedules = candidate_schedules(daily, frozen.hmm, RANGE)
    training = weekly[: frozen.training_weeks]
    labels = viterbi(training, frozen.hmm)
    occupancy = np.bincount(labels, minlength=4) / len(labels)

    OUT.mkdir(parents=True, exist_ok=True)
    _ = (OUT / "schedules.json").write_text(
        json.dumps(schedules, indent=2, sort_keys=True) + "\n"
    )
    np.savez(
        OUT / "model.npz",
        start=frozen.hmm.start,
        transition=frozen.hmm.transition,
        means=frozen.hmm.means,
        covs=frozen.hmm.covs,
        loglik=np.array(frozen.hmm.loglik),
        scale=frozen.scale,
        selected_seed=np.array(frozen.selected_seed),
        seed_loglik=np.array(frozen.seed_loglik),
        state_order=frozen.state_order,
    )
    metadata = {
        "generated_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "cache_key": key,
        "training": {
            "factor_order": ["market", "growth", "d3m", "d10y", "gold"],
            "first_week_end": f"{week_ends[0]:%Y-%m-%d}",
            "last_week_end": f"{week_ends[frozen.training_weeks - 1]:%Y-%m-%d}",
            "weeks": frozen.training_weeks,
            "selected_seed": frozen.selected_seed,
            "seed_loglik": list(frozen.seed_loglik),
            "state_order_from_raw": frozen.state_order.tolist(),
            "scale": frozen.scale.tolist(),
            "start_probability": frozen.hmm.start.tolist(),
            "transition_probability": frozen.hmm.transition.tolist(),
            "weekly_factor_means": frozen.hmm.means.tolist(),
            "weekly_factor_covariance_diagonal": np.diagonal(
                frozen.hmm.covs, axis1=1, axis2=2
            ).tolist(),
            "nasdaq_weekly_means": (
                frozen.hmm.means[:, 0] + frozen.hmm.means[:, 1]
            ).tolist(),
            "state_occupancy": occupancy.tolist(),
        },
        "schedule": {
            "first_month": RANGE.first[:7],
            "last_month": RANGE.last[:7],
            "months": len(next(iter(schedules.values()))),
            "candidates": list(CANDIDATES),
        },
    }
    _ = (OUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    _ = (OUT / "cache_key.json").write_text(json.dumps(key, sort_keys=True))
    print(f"wrote regime mapping artifacts: {OUT}")
    return False


def main() -> None:
    if "--help" in sys.argv[1:]:
        print(__doc__)
        return
    unknown = set(sys.argv[1:]).difference({"--force"})
    if unknown:
        raise SystemExit(f"unknown arguments: {sorted(unknown)}")
    _ = prepare(force="--force" in sys.argv[1:])


if __name__ == "__main__":
    main()
