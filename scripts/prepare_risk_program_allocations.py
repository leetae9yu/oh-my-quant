"""Prepare frozen A1-A3/B1-B3 inputs and schedules without portfolio replay.

Usage:
  taskset -c 0 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run python -m scripts.prepare_risk_program_allocations

Outputs under ``data/processed/risk_lab``:
  allocation_inputs.npz
      ``assets`` [4], ``static_gate_rates`` [3], ``decision_month`` [N],
      ``funding_ns`` [N], ``label_end_cutoff_ns`` [N], ``mean_usd`` [N,4],
      ``cov_usd`` [N,4,4], ``historical_usd120x4`` [N,120,4],
      ``historical_fx120`` [N,120], ``mean_krw`` [N,4],
      ``cov_krw`` [N,4,4], ``scenarios_krw`` [N,120,4],
      ``scenarios_usd_empirical`` [N,120,4],
      ``scenarios_usd_gaussian`` [N,120,4], ``spy_risk_caps`` [N,4],
      full historical label/FX quote timestamps [N,120], and seeds [N].
  allocation_inputs.schema.json
      Machine-readable dimensions, units, ordering, and causal timing rules.
  allocation_schedules.json
      Twelve policy keys, then YYYY-MM, then SPY/QQQ/GLD/BIL weights.
  allocation_diagnostics.jsonl
      Local full means, covariances, off-diagonals, caps, bootstrap matrices,
      CUSUM alarms, scenario diagnostics, decision times, and label cutoffs.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never, override

import numpy as np
import pandas as pd  # noqa: PANDAS_OK

from omq.research.conditional_inputs import holding_panel, learning_daily
from omq.research.risk_program_inputs import (
    ASSETS,
    RiskProgramInputCache,
    build_input_cache,
)
from omq.strategies.risk_program_allocation import (
    SchedulePreparationInfeasible,
    SchedulePreparationSuccess,
    prepare_schedules,
)
from omq.strategies.risk_program_diagnostics import PolicyDiagnostic

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data/processed/risk_lab"
DEFAULT_FX = ROOT / "data/raw/fx_gbp_daily_h2.parquet"
type JsonScalar = str | float | int | bool | None
type JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True, slots=True)
class PreparationFailed(Exception):
    decision_month: str
    policy: str
    constraint: str
    diagnostic: str

    @override
    def __str__(self) -> str:
        return (
            f"{self.decision_month} {self.policy} infeasible "
            f"({self.constraint}): {self.diagnostic}"
        )


def _timestamp_matrix(rows: tuple[tuple[str, ...], ...]) -> np.ndarray:
    return np.asarray(
        [[pd.Timestamp(value).value for value in row] for row in rows],
        dtype=np.int64,
    )


def write_input_cache(cache: RiskProgramInputCache, output: Path) -> None:
    """Persist the parent-usable, pickle-free shared input cache."""
    records = cache.records
    np.savez_compressed(
        output / "allocation_inputs.npz",
        assets=np.asarray(cache.assets),
        static_gate_rates=cache.static_gate_rates,
        decision_month=np.asarray([row.decision_month for row in records]),
        funding_ns=np.asarray(
            [row.funding.value for row in records], dtype=np.int64
        ),
        label_end_cutoff_ns=np.asarray(
            [row.label_end_cutoff.value for row in records], dtype=np.int64
        ),
        mean_usd=np.stack([row.mean_usd for row in records]),
        cov_usd=np.stack([row.cov_usd for row in records]),
        historical_usd120x4=np.stack(
            [row.historical_usd120x4 for row in records]
        ),
        historical_fx120=np.stack([row.historical_fx120 for row in records]),
        mean_krw=np.stack([row.mean_krw for row in records]),
        cov_krw=np.stack([row.cov_krw for row in records]),
        scenarios_krw=np.stack([row.scenarios_krw for row in records]),
        scenarios_usd_empirical=np.stack(
            [row.scenarios_usd_empirical for row in records]
        ),
        scenarios_usd_gaussian=np.stack(
            [row.scenarios_usd_gaussian for row in records]
        ),
        spy_risk_caps=np.asarray([
            (
                row.spy_risk_caps.usd_volatility,
                row.spy_risk_caps.usd_es_loss,
                row.spy_risk_caps.krw_volatility,
                row.spy_risk_caps.krw_es_loss,
            )
            for row in records
        ]),
        historical_label_end_ns=_timestamp_matrix(
            tuple(row.historical_label_ends for row in records)
        ),
        historical_fx_start_quote_ns=_timestamp_matrix(
            tuple(row.historical_fx_start_quotes for row in records)
        ),
        historical_fx_end_quote_ns=_timestamp_matrix(
            tuple(row.historical_fx_end_quotes for row in records)
        ),
        gaussian_seed=np.asarray(
            [row.gaussian_seed for row in records], dtype=np.uint64
        ),
    )


def _schema() -> dict[str, JsonValue]:
    return {
        "version": "risk-program-allocation-inputs-v1",
        "asset_order": list(ASSETS),
        "observations": "120 completed holding labels per decision",
        "maturity": "every historical_label_end_ns is strictly before funding_ns",
        "mean": "sample mean shrunk toward BIL by 120/(120+60)",
        "covariance": "50:50 sample covariance and its diagonal",
        "fx": "separate simple USDKRW holding return from strictly prior quotes",
        "scenario_matching": "sample ddof=1 mean/covariance, 120 joint rows",
        "spy_risk_caps": [
            "usd_volatility",
            "usd_es_loss",
            "krw_volatility",
            "krw_es_loss",
        ],
        "static_gate_rates": "1985-01 through 1999-12 signals only",
        "timestamps": "int64 nanoseconds since Unix epoch; funding is KST",
        "arrays": {
            "historical_usd120x4": "[decision, observation, asset]",
            "historical_fx120": "[decision, observation]",
            "cov_usd/cov_krw": "[decision, asset, asset], full off-diagonals",
            "scenarios_*": "[decision, scenario, asset]",
            "historical_*_ns": "[decision, observation]",
        },
    }


def _diagnostic_json(row: PolicyDiagnostic) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {
        "decision_month": row.decision_month,
        "funding": row.funding,
        "label_end_cutoff": row.label_end_cutoff,
        "policy": row.policy,
        "status": row.status,
        "weights": row.weights.tolist(),
        "mean_usd": row.mean_usd.tolist(),
        "covariance_usd": row.covariance_usd.tolist(),
        "risk_forecast": row.risk_forecast,
        "risk_cap": row.risk_cap,
        "objective": row.objective,
        "target_change": row.target_change,
        "solver": row.solver,
        "message": row.message,
    }
    if row.bootstrap_mean_covariance is not None:
        payload["bootstrap_mean_covariance"] = (
            row.bootstrap_mean_covariance.tolist()
        )
    if row.cusum is not None:
        payload["cusum"] = row.cusum
        payload["alarm"] = bool(row.alarm)
        payload["adaptive_episode_remaining"] = int(
            row.adaptive_episode_remaining or 0
        )
    if row.gaussian_seed is not None:
        payload["gaussian_seed"] = row.gaussian_seed
    if row.scenario_mean_error is not None:
        payload["scenario_mean_error"] = row.scenario_mean_error
        payload["scenario_covariance_error"] = float(
            row.scenario_covariance_error or 0
        )
    return payload


def prepare(output: Path = DEFAULT_OUTPUT, fx_path: Path = DEFAULT_FX) -> None:
    """Build local inputs and schedules; never execute a portfolio backtest."""
    cache = build_input_cache(
        holding_panel(learning_daily()),
        pd.read_parquet(fx_path),
    )
    outcome = prepare_schedules(cache)
    output.mkdir(parents=True, exist_ok=True)
    write_input_cache(cache, output)
    _ = (output / "allocation_inputs.schema.json").write_text(
        json.dumps(_schema(), indent=2, sort_keys=True) + "\n"
    )
    match outcome:
        case SchedulePreparationSuccess(schedules=schedules, diagnostics=diagnostics):
            failure = None
        case SchedulePreparationInfeasible(
            schedules=schedules,
            diagnostics=diagnostics,
            failure=failure,
        ):
            pass
        case unreachable:
            assert_never(unreachable)
    _ = (output / "allocation_schedules.json").write_text(
        json.dumps(schedules, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    rows = [_diagnostic_json(row) for row in diagnostics]
    if failure is not None:
        rows.append({
            "decision_month": failure.decision_month,
            "policy": failure.policy,
            "status": "infeasible",
            "constraint": failure.constraint,
            "risk_cap": failure.risk_cap,
            "diagnostic": failure.diagnostic,
        })
    _ = (output / "allocation_diagnostics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    )
    if failure is not None:
        raise PreparationFailed(
            failure.decision_month,
            failure.policy,
            failure.constraint,
            failure.diagnostic,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fx", type=Path, default=DEFAULT_FX)
    arguments = parser.parse_args()
    prepare(arguments.output, arguments.fx)


if __name__ == "__main__":
    main()
