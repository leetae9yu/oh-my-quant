"""Prepare preregistered H1 M00/M01/M10/M11 schedules and diagnostics.

Usage: uv run python -m scripts.prepare_moment_ablation
Writes ignored artifacts under data/processed/next_experiments/.
"""

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, override
from zoneinfo import ZoneInfo

import numpy as np

from omq.data.panel import kst_closes
from omq.models.factors import HMM, filter_probabilities
from omq.research.conditional_inputs import holding_panel, learning_daily
from omq.research.moment_ablation import (
    decision_probabilities,
    run_moment_ablation,
)
from omq.strategies.conditional_allocator import FEASIBILITY_TOLERANCE
from omq.strategies.four_regime import weekly_factors
from scripts.run_routing_multi import daily_inputs

ROOT: Final = Path(__file__).resolve().parents[1]
OUT: Final = ROOT / "data/processed/next_experiments"
MODEL: Final = ROOT / "data/processed/regime_mapping/model.npz"
CONTROLS: Final = ROOT / "data/processed/conditional_policy"
SPEC: Final = ROOT / "research/next_experiments/next_hypotheses_2026-10-03.md"
TOLERANCE: Final = FEASIBILITY_TOLERANCE
INPUTS: Final = {
    "long_history": ROOT / "data/raw/long_history.parquet",
    "treasury_yields": ROOT / "data/raw/treasury_yields.parquet",
    "lbma_gold_pm": ROOT / "data/raw/lbma_gold_pm.parquet",
    "crsp_etf_daily": ROOT / "data/raw/crsp_etf_daily.parquet",
    "crsp_qld_daily": ROOT / "data/raw/crsp_qld_daily.parquet",
    "frozen_model": MODEL,
    "b1_control": CONTROLS / "b_schedules.json",
    "b2_control": CONTROLS / "b_uniform_schedule.json",
}
CODE: Final = {
    "preparer": Path(__file__),
    "moment_ablation": ROOT / "src/omq/research/moment_ablation.py",
    "conditional_inputs": ROOT / "src/omq/research/conditional_inputs.py",
    "conditional_moments": ROOT / "src/omq/research/conditional_moments.py",
    "allocator": ROOT / "src/omq/strategies/conditional_allocator.py",
    "hmm": ROOT / "src/omq/models/factors.py",
    "factors": ROOT / "src/omq/strategies/four_regime.py",
    "daily_inputs": ROOT / "scripts/run_routing_multi.py",
    "session_timestamps": ROOT / "src/omq/data/panel.py",
    "funding_calendar": ROOT / "src/omq/strategies/hedge_routing.py",
}


@dataclass(frozen=True, slots=True)
class ReproductionError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model() -> HMM:
    with np.load(MODEL) as saved:
        return HMM(
            saved["start"],
            saved["transition"],
            saved["means"],
            saved["covs"],
            float(saved["loglik"]),
        )


def _load_control(path: Path, name: str) -> dict[str, dict[str, float]]:
    with path.open() as handle:
        payload: dict[str, dict[str, dict[str, float]]] = json.load(handle)
    return payload[name]


def maximum_schedule_difference(
    actual: dict[str, dict[str, float]],
    expected: dict[str, dict[str, float]],
) -> float:
    """Return the maximum absolute weight difference after exact key checks."""
    if actual.keys() != expected.keys():
        raise ReproductionError("control reproduction month keys differ")
    maximum = 0.0
    for month, actual_weights in actual.items():
        expected_weights = expected[month]
        if actual_weights.keys() != expected_weights.keys():
            raise ReproductionError(
                f"control reproduction ticker keys differ in {month}"
            )
        maximum = max(
            maximum,
            max(
                abs(actual_weights[ticker] - expected_weights[ticker])
                for ticker in actual_weights
            ),
        )
    return maximum


def prepare() -> tuple[float, float]:
    """Generate H1 artifacts from the frozen model and exact existing inputs."""
    model = _load_model()
    regime_daily = daily_inputs()
    weekly, week_ends = weekly_factors(regime_daily)
    forward = filter_probabilities(weekly, model)
    week_closes = kst_closes(week_ends)

    daily = learning_daily()
    panel = holding_panel(daily)
    probabilities = decision_probabilities(panel.funding, week_closes, forward)
    run = run_moment_ablation(panel, probabilities)
    b2 = _load_control(CONTROLS / "b_uniform_schedule.json", "B2_uniform")
    b1 = _load_control(CONTROLS / "b_schedules.json", "B1_conditional")
    m00_delta = maximum_schedule_difference(run.schedules["M00"], b2)
    m11_delta = maximum_schedule_difference(run.schedules["M11"], b1)
    if max(m00_delta, m11_delta) > TOLERANCE:
        raise ReproductionError(
            f"H1 controls exceed numerical tolerance: M00/B2={m00_delta:.17g}, "
            f"M11/B1={m11_delta:.17g}"
        )

    OUT.mkdir(parents=True, exist_ok=True)
    _ = (OUT / "h1_schedules.json").write_text(
        json.dumps(
            run.schedules,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    run.diagnostics.to_parquet(OUT / "h1_diagnostics.parquet", index=False)
    source_counts = {
        asset: {
            str(source): int(count)
            for source, count in daily.sources[asset].value_counts().items()
        }
        for asset in daily.sources
    }
    provenance = {
        "generated_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "format": "h1-moment-ablation-v1",
        "spec_sha256": file_sha256(SPEC),
        "inputs": {name: file_sha256(path) for name, path in INPUTS.items()},
        "code": {name: file_sha256(path) for name, path in CODE.items()},
        "contracts": {
            "holding_return": "next_execution_close_to_next_execution_close",
            "maturity_rule": "label_end_strictly_before_current_funding",
            "training_observations": 120,
            "risk_cap": "0.9_times_unconditional_SPY_holding_volatility",
            "initial_previous_target": "BIL_100",
            "qld_first_eligible_month": "2006-07",
            "optimizer": "unchanged_conditional_allocator_SLSQP",
            "candidate_previous_targets": "independent",
            "conditional_covariance": "within_state_plus_between_state_mean_dispersion",
        },
        "reproduction": {
            "tolerance": TOLERANCE,
            "M00_vs_B2_max_abs_weight_difference": m00_delta,
            "M11_vs_B1_max_abs_weight_difference": m11_delta,
        },
        "source_counts": source_counts,
    }
    _ = (OUT / "h1_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote H1 moment ablation artifacts: {OUT}")
    print(f"M00/B2 maximum schedule difference: {m00_delta:.17g}")
    print(f"M11/B1 maximum schedule difference: {m11_delta:.17g}")
    return m00_delta, m11_delta


def main() -> None:
    if "--help" in sys.argv[1:]:
        print(__doc__)
        return
    if sys.argv[1:]:
        raise SystemExit(f"unknown arguments: {sorted(sys.argv[1:])}")
    _ = prepare()


if __name__ == "__main__":
    main()
