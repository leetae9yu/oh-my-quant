"""Resumable annual fitting and aggregate publication for frozen E1-E3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import duckdb
import polars as pl

from omq.data.risk_equity_panel import configure_duckdb
from omq.research.equity_risk_artifacts import (
    AnnualState,
    ArtifactPaths,
    Fingerprint,
    build_fingerprint,
    is_resumable,
    read_audit,
    write_predictions,
    write_state,
)
from omq.research.equity_risk_contracts import AnnualWindow
from omq.research.equity_risk_data import annual_input_paths, load_annual_data
from omq.research.equity_risk_diagnostics import (
    missing_label_diagnostics,
    stability_metrics,
)
from omq.research.equity_risk_metrics import (
    calibration_bins,
    monthly_metrics,
    summary_metrics,
)
from omq.research.equity_risk_models import fit_annual_predictions
from omq.research.equity_risk_portfolios import (
    PortfolioState,
    risk_sort_portfolios,
)

SPECIFICATION: Final = "research/risk_lab/preregistered_risk_model_program.md"


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Paths and inclusive target-year range for one runner invocation."""

    root: Path
    panel_dir: Path
    artifacts: ArtifactPaths
    first_year: int
    last_year: int


def code_paths(root: Path) -> tuple[Path, ...]:
    """Return every source file capable of changing annual predictions."""
    modules = tuple(
        sorted(
            (root / "src/omq/research").glob("equity_risk_*.py"),
            key=str,
        )
    )
    return (
        *modules,
        root / "src/omq/data/risk_equity_panel.py",
        root / "scripts/run_equity_risk_models.py",
    )


def annual_fingerprint(config: RunConfig, year: int) -> Fingerprint:
    """Build the exact per-year panel/code/specification fingerprint."""
    window = AnnualWindow.for_year(year)
    inputs = annual_input_paths(config.panel_dir, window)
    return build_fingerprint(
        inputs,
        code_paths(config.root),
        config.root / SPECIFICATION,
    )


def run_annual_fit(
    connection: duckdb.DuckDBPyConnection,
    config: RunConfig,
    year: int,
) -> AnnualState:
    """Resume or execute one annual fit and persist its licensed predictions."""
    window = AnnualWindow.for_year(year)
    fingerprint = annual_fingerprint(config, year)
    if is_resumable(config.artifacts, year, fingerprint):
        return AnnualState(
            year,
            "skipped",
            fingerprint,
            audit=read_audit(config.artifacts, year),
        )
    annual = load_annual_data(connection, config.panel_dir, window)
    predictions = fit_annual_predictions(annual.train, annual.evaluation)
    write_predictions(config.artifacts, year, predictions)
    state = AnnualState(year, "complete", fingerprint, audit=annual.audit)
    write_state(config.artifacts, state)
    return state


def _status_frame(states: list[AnnualState]) -> pl.DataFrame:
    rows: list[dict[str, str | int | None]] = []
    for state in states:
        audit = state.audit
        rows.append({
            "evaluation_year": state.year,
            "status": state.status,
            "fingerprint": state.fingerprint.combined,
            "train_start": None if audit is None else str(audit.train_start),
            "train_cutoff": None if audit is None else str(audit.train_cutoff),
            "train_max_target_month": (
                None if audit is None else str(audit.train_max_target_month)
            ),
            "training_years": None if audit is None else audit.training_years,
            "training_rows": None if audit is None else audit.training_rows,
            "evaluation_rows": None if audit is None else audit.evaluation_rows,
            "evaluation_observed_rows": (
                None if audit is None else audit.evaluation_observed_rows
            ),
            "failure": state.failure,
        })
    return pl.DataFrame(rows)


def write_annual_status(config: RunConfig, states: list[AnnualState]) -> None:
    """Publish annual coverage, causal cutoffs, fingerprints, and failures."""
    config.artifacts.public_root.mkdir(parents=True, exist_ok=True)
    _status_frame(states).write_csv(
        config.artifacts.public_root / "equity_risk_annual_fit_audit.csv"
    )


def aggregate_artifacts(config: RunConfig) -> None:
    """Stream annual row predictions into publishable aggregate CSV artifacts."""
    monthly_parts: list[pl.DataFrame] = []
    calibration_parts: list[pl.DataFrame] = []
    stability_parts: list[pl.DataFrame] = []
    missing_parts: list[pl.DataFrame] = []
    portfolio_parts: list[pl.DataFrame] = []
    portfolio_state = PortfolioState()
    for year in range(config.first_year, config.last_year + 1):
        predictions = pl.read_parquet(config.artifacts.prediction(year))
        monthly_parts.append(monthly_metrics(predictions))
        calibration_parts.append(
            calibration_bins(predictions).with_columns(
                pl.lit(year).alias("evaluation_year")
            )
        )
        stability_parts.append(
            stability_metrics(predictions).with_columns(
                pl.lit(year).alias("evaluation_year")
            )
        )
        missing_parts.append(
            missing_label_diagnostics(predictions).with_columns(
                pl.lit(year).alias("evaluation_year")
            )
        )
        portfolio = risk_sort_portfolios(predictions, portfolio_state)
        portfolio_parts.append(portfolio.rows)
        portfolio_state = portfolio.state
    monthly = pl.concat(monthly_parts, how="diagonal_relaxed")
    outputs = {
        "equity_risk_monthly_metrics.csv": monthly,
        "equity_risk_model_summary.csv": summary_metrics(monthly),
        "equity_risk_tail_calibration.csv": pl.concat(
            calibration_parts, how="diagonal_relaxed"
        ),
        "equity_risk_stability.csv": pl.concat(
            stability_parts, how="diagonal_relaxed"
        ),
        "equity_risk_missing_labels.csv": pl.concat(
            missing_parts, how="diagonal_relaxed"
        ),
        "equity_risk_portfolios.csv": pl.concat(
            portfolio_parts, how="diagonal_relaxed"
        ),
    }
    config.artifacts.public_root.mkdir(parents=True, exist_ok=True)
    for filename, frame in outputs.items():
        frame.write_csv(config.artifacts.public_root / filename)


def run_program(config: RunConfig) -> list[AnnualState]:
    """Run annual fits, record any failure, then publish aggregate diagnostics."""
    states: list[AnnualState] = []
    with duckdb.connect() as connection:
        configure_duckdb(
            connection,
            config.artifacts.local_root / ".duckdb_tmp",
        )
        for year in range(config.first_year, config.last_year + 1):
            try:
                state = run_annual_fit(connection, config, year)
            except Exception as error:  # noqa: BROAD_EXCEPT_OK
                try:
                    fingerprint = annual_fingerprint(config, year)
                except Exception:  # noqa: BROAD_EXCEPT_OK
                    fingerprint = build_fingerprint(
                        (),
                        code_paths(config.root),
                        config.root / SPECIFICATION,
                    )
                failed = AnnualState(
                    year,
                    "failed",
                    fingerprint,
                    failure=f"{type(error).__name__}: {error}",
                )
                write_state(config.artifacts, failed)
                states.append(failed)
                write_annual_status(config, states)
                raise
            states.append(state)
            print(f"EQUITY_RISK year={year} status={state.status}", flush=True)
    write_annual_status(config, states)
    aggregate_artifacts(config)
    return states
