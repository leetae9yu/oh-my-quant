"""Bounded annual panel ingestion and causal split audits for E1-E3."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import override

import duckdb
import polars as pl

from omq.research.equity_risk_contracts import (
    MINIMUM_TRAIN_YEARS,
    AnnualWindow,
    required_panel_columns,
)


@dataclass(frozen=True, slots=True)
class AnnualData:
    """Training and evaluation rows for one annual fit."""

    train: pl.DataFrame
    evaluation: pl.DataFrame
    audit: CutoffAudit
    input_paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class CutoffAudit:
    """Observed evidence that labels matured before the annual cutoff."""

    evaluation_year: int
    train_start: date
    train_cutoff: date
    train_max_target_month: date
    training_years: int
    training_rows: int
    evaluation_rows: int
    evaluation_observed_rows: int


@dataclass(frozen=True, slots=True)
class EquityRiskDataError(RuntimeError):
    """Raised when panel coverage cannot satisfy a frozen annual fit."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def annual_input_paths(panel_dir: Path, window: AnnualWindow) -> tuple[Path, ...]:
    """Return existing signal-year shards that can enter one annual fit."""
    first_signal_year = window.evaluation_year - 11
    candidates = tuple(
        panel_dir / f"{year}.parquet"
        for year in range(first_signal_year, window.evaluation_year + 1)
    )
    paths = tuple(path for path in candidates if path.exists())
    if not paths:
        raise EquityRiskDataError(f"no panel shards found in {panel_dir}")
    return paths


def _parquet_list(paths: tuple[Path, ...]) -> str:
    quoted = ", ".join(
        f"'{path.as_posix().replace(chr(39), chr(39) * 2)}'" for path in paths
    )
    return f"[{quoted}]"


def load_annual_data(
    connection: duckdb.DuckDBPyConnection,
    panel_dir: Path,
    window: AnnualWindow,
) -> AnnualData:
    """Load one bounded annual fit and prove its causal target cutoff."""
    paths = annual_input_paths(panel_dir, window)
    relation = f"read_parquet({_parquet_list(paths)}, union_by_name=true)"
    columns = required_panel_columns()
    projection = ", ".join(f'"{column}"' for column in columns)
    train = connection.execute(
        f"""
        SELECT {projection}
        FROM {relation}
        WHERE target_observed
          AND target_second_moment IS NOT NULL
          AND target_month >= ?
          AND target_month < ?
        ORDER BY target_month, permno
        """,
        [window.train_start, window.train_cutoff],
    ).pl(rows_per_batch=65_536)
    evaluation = connection.execute(
        f"""
        SELECT {projection}
        FROM {relation}
        WHERE target_month >= ?
          AND target_month < ?
        ORDER BY target_month, permno
        """,
        [window.train_cutoff, window.evaluation_end],
    ).pl(rows_per_batch=65_536)
    if train.is_empty():
        raise EquityRiskDataError(
            f"{window.evaluation_year}: no matured training labels"
        )
    if evaluation.is_empty():
        raise EquityRiskDataError(
            f"{window.evaluation_year}: no evaluation rows"
        )
    train_max = train.get_column("target_month").max()
    if not isinstance(train_max, date):
        raise EquityRiskDataError("training target_month has an invalid type")
    training_years = int(
        train.select(pl.col("target_month").dt.year().n_unique()).item()
    )
    training_months = train.get_column("target_month").n_unique()
    if training_months < 12 * MINIMUM_TRAIN_YEARS:
        raise EquityRiskDataError(
            f"{window.evaluation_year}: {training_months} matured training "
            f"months; minimum is {12 * MINIMUM_TRAIN_YEARS}"
        )
    if train_max >= window.train_cutoff:
        raise EquityRiskDataError(
            f"{window.evaluation_year}: training label {train_max} is not matured"
        )
    return AnnualData(
        train=train,
        evaluation=evaluation,
        audit=CutoffAudit(
            evaluation_year=window.evaluation_year,
            train_start=window.train_start,
            train_cutoff=window.train_cutoff,
            train_max_target_month=train_max,
            training_years=training_years,
            training_rows=train.height,
            evaluation_rows=evaluation.height,
            evaluation_observed_rows=int(
                evaluation.get_column("target_observed").sum()
            ),
        ),
        input_paths=paths,
    )
