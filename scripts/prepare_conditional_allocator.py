"""Prepare preregistered B0/B1 monthly target schedules and diagnostics.

Usage: uv run python -m scripts.prepare_conditional_allocator
Writes ignored artifacts under data/processed/conditional_policy/.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.models.factors import HMM, filter_probabilities
from omq.research.conditional_inputs import holding_panel, learning_daily
from omq.research.conditional_moments import (
    conditional_moments,
    matured_window,
    unconditional_moments,
)
from omq.strategies.conditional_allocator import (
    ASSETS,
    AllocationProblem,
    AllocationResult,
    bil_target,
    optimize,
)
from omq.strategies.four_regime import weekly_factors
from scripts.prepare_regime_mapping import OUT as MODEL_DIR
from scripts.prepare_regime_mapping import prepare as prepare_regime_mapping
from scripts.run_routing_multi import daily_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/conditional_policy"
SPEC = ROOT / "research/conditional_policy/README.md"
FIRST_MONTH = pd.Period("2000-01", freq="M")
QLD_FIRST_MONTH = pd.Period("2006-07", freq="M")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model() -> HMM:
    _ = prepare_regime_mapping()
    with np.load(MODEL_DIR / "model.npz") as saved:
        return HMM(
            saved["start"],
            saved["transition"],
            saved["means"],
            saved["covs"],
            float(saved["loglik"]),
        )


def _decision_probabilities(
    fundings: pd.DatetimeIndex,
    week_closes: pd.DatetimeIndex,
    forward: np.ndarray,
) -> pd.DataFrame:
    values = np.full((len(fundings), forward.shape[1]), np.nan)
    positions = np.asarray(week_closes.searchsorted(fundings, side="left")) - 1
    valid = positions >= 0
    values[valid] = forward[positions[valid]]
    months = pd.PeriodIndex(fundings.tz_localize(None), freq="M")
    return pd.DataFrame(
        values,
        index=months,
        columns=[f"state_{state}" for state in range(forward.shape[1])],
    )


def _diagnostic_row(
    month: pd.Period,
    model: str,
    result: AllocationResult,
    effective_samples: np.ndarray,
) -> dict[str, str | float | int | bool]:
    row: dict[str, str | float | int | bool] = {
        "month": str(month),
        "model": model,
        "risk_forecast": result.forecast_risk,
        "risk_cap": result.risk_cap,
        "objective": result.objective,
        "target_change": result.target_change,
        "iterations": result.iterations,
        "converged": True,
        "convergence_message": result.convergence_message,
    }
    for state, sample in enumerate(effective_samples):
        row[f"n_eff_state_{state}"] = float(sample)
    return row


def prepare() -> None:
    """Generate global B0/B1 schedules without running portfolio experiments."""
    model = _load_model()
    regime_daily = daily_inputs()
    weekly, week_ends = weekly_factors(regime_daily)
    forward = filter_probabilities(weekly, model)
    week_closes = kst_closes(week_ends)

    daily = learning_daily()
    panel = holding_panel(daily)
    probabilities = _decision_probabilities(panel.funding, week_closes, forward)
    columns = panel.returns.columns.tolist()
    asset_positions = np.array([columns.index(asset) for asset in ASSETS], dtype=np.int64)
    schedules: dict[str, dict[str, dict[str, float]]] = {
        "B0_unconditional": {},
        "B1_conditional": {},
    }
    previous = {
        "B0_unconditional": bil_target(),
        "B1_conditional": bil_target(),
    }
    diagnostics: list[dict[str, str | float | int | bool]] = []

    for row, funding in enumerate(panel.funding):
        month = panel.returns.index[row]
        if month < FIRST_MONTH:
            continue
        history = matured_window(panel, probabilities, funding)
        baseline = unconditional_moments(history.returns)
        conditional = conditional_moments(
            history,
            probabilities.loc[month].to_numpy(dtype=float),
            baseline,
        )
        risk_cap = 0.9 * float(history.returns["SPY"].std(ddof=1))
        eligible = month >= QLD_FIRST_MONTH
        expected = {
            "B0_unconditional": baseline.mean[asset_positions],
            "B1_conditional": conditional.mixture.mean[asset_positions],
        }
        covariance = {
            "B0_unconditional": baseline.covariance[asset_positions][
                :, asset_positions
            ],
            "B1_conditional": conditional.mixture.covariance[asset_positions][
                :, asset_positions
            ],
        }
        samples = {
            "B0_unconditional": np.full(forward.shape[1], len(history.returns)),
            "B1_conditional": conditional.effective_samples,
        }
        for name in schedules:
            result = optimize(AllocationProblem(
                expected[name],
                covariance[name],
                risk_cap,
                previous[name],
                eligible,
            ))
            schedules[name][str(month)] = result.as_weights()
            diagnostics.append(_diagnostic_row(month, name, result, samples[name]))
            previous[name] = result.weights

    OUT.mkdir(parents=True, exist_ok=True)
    _ = (OUT / "b_schedules.json").write_text(
        json.dumps(schedules, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    pd.DataFrame(diagnostics).to_parquet(OUT / "b_monthly_diagnostics.parquet", index=False)
    source_counts = {
        asset: {
            str(source): int(count)
            for source, count in daily.sources[asset].value_counts().items()
        }
        for asset in daily.sources
    }
    provenance = {
        "generated_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "spec_sha256": _sha256(SPEC),
        "frozen_model_sha256": _sha256(MODEL_DIR / "model.npz"),
        "holding_return_contract": "next_execution_close_to_next_execution_close",
        "maturity_rule": "label_end_strictly_before_current_funding",
        "training_observations": 120,
        "source_counts": source_counts,
    }
    _ = (OUT / "b_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote conditional allocator artifacts: {OUT}")


def main() -> None:
    if "--help" in sys.argv[1:]:
        print(__doc__)
        return
    if sys.argv[1:]:
        raise SystemExit(f"unknown arguments: {sorted(sys.argv[1:])}")
    prepare()


if __name__ == "__main__":
    main()
