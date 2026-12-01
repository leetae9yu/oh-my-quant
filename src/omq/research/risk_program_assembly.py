"""Assemble the frozen family without filling missing history or flipping signs."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.research.risk_native_replay import NativeReplay

from omq.research.risk_program_inference import (
    PRIMARY_IDS, PORTFOLIO_PAIRS, ComparisonPanel, InferenceInputError,
)

CALENDAR = pd.period_range("2000-01", "2025-12", freq="M")
F_CALENDAR = pd.period_range("2008-06", "2025-12", freq="M")


@dataclass(frozen=True)
class PrimaryContrast:
    identifier: str
    improvement: pd.Series
    complete: bool


def family_panel(contrasts: list[PrimaryContrast]) -> ComparisonPanel:
    """Keep 312 calendar months and require each registered evaluation interval."""
    keyed = {contrast.identifier: contrast for contrast in contrasts}
    if len(contrasts) != len(PRIMARY_IDS) or set(keyed) != set(PRIMARY_IDS):
        raise InferenceInputError("Exactly the 57 registered contrasts are required")
    columns: list[NDArray[np.float64]] = []
    completed: list[bool] = []
    for name in PRIMARY_IDS:
        contrast = keyed[name]
        values = contrast.improvement.copy()
        values.index = pd.PeriodIndex(values.index, freq="M")
        if values.index.has_duplicates or not values.index.isin(CALENDAR).all():
            raise InferenceInputError(f"{name}: duplicate or out-of-period months")
        expected = F_CALENDAR if name in ("F1", "F2") else CALENDAR
        if name in ("F1", "F2") and values.loc[values.index < expected[0]].notna().any():
            raise InferenceInputError(f"{name}: fabricated pre-evaluation observations")
        aligned = values.reindex(CALENDAR).to_numpy(dtype=float)
        if np.isinf(aligned).any():
            raise InferenceInputError(f"{name}: infinite improvement")
        columns.append(aligned)
        completed.append(contrast.complete and bool(np.isfinite(values.reindex(expected)).all()))
    return ComparisonPanel(
        tuple(CALENDAR.astype(str)), PRIMARY_IDS, np.column_stack(columns), tuple(completed),
    )


def load_primary_accounts(manifest: Path, cohort: str) -> dict[str, NativeReplay]:
    """Read only complete full-period taxed account definitions from the full run."""
    metadata = json.loads(manifest.read_text())
    if metadata["full_only"]:
        raise InferenceInputError(f"{manifest.name}: rolling research is not complete")
    accounts: dict[str, NativeReplay] = {}
    keys: set[str] = set()
    with (manifest.parent / metadata["cache"]).open() as stream:
        for line in stream:
            entry = json.loads(line)
            keys.add(entry["key"])
            result = NativeReplay(**entry["result"])
            metrics = result.metrics
            if (
                metrics["cohort"] == cohort and metrics["horizon"] == "full"
                and metrics["accounting"] == "taxed"
                and metrics.get("sensitivity", "base") == "base"
            ):
                candidate = metrics["candidate"]
                if not isinstance(candidate, str):
                    raise InferenceInputError("Replay candidate must be a string")
                accounts[candidate] = result
    if len(keys) != metadata["jobs"]:
        raise InferenceInputError(f"{manifest.name}: incomplete replay cache")
    return accounts


def portfolio_contrasts(
    native: dict[str, NativeReplay], retail: dict[str, NativeReplay],
) -> list[PrimaryContrast]:
    contrasts: list[PrimaryContrast] = []
    for name, treatment, control in PORTFOLIO_PAIRS:
        accounts = retail if name.startswith("F") else native
        a, b = accounts[treatment], accounts[control]
        complete = a.metrics["status"] == b.metrics["status"] == "complete"
        treated = pd.Series(a.monthly_logs, dtype=float)
        baseline = pd.Series(b.monthly_logs, dtype=float)
        contrasts.append(PrimaryContrast(name, treated - baseline, complete))
    return contrasts


def equity_contrasts(monthly: pd.DataFrame, annual_audit: pd.DataFrame) -> list[PrimaryContrast]:
    complete = (
        set(annual_audit.evaluation_year) == set(range(2000, 2026))
        and annual_audit.status.isin(["complete", "skipped"]).all()
    )
    primary = monthly.loc[monthly.model_family.eq("hgb_poisson")].copy()
    primary["month"] = pd.PeriodIndex(pd.to_datetime(primary.target_month), freq="M")
    losses = primary.pivot(index="month", columns="feature_set", values="mean_qlike")
    counts = primary.pivot(index="month", columns="feature_set", values="observations")
    contrasts: list[PrimaryContrast] = []
    for name, feature in (("E1", "behavior"), ("E2", "fund"), ("E3", "liquidity")):
        if not counts["base"].equals(counts[feature]):
            raise InferenceInputError(f"{name}: primary models did not score the same observations")
        contrasts.append(PrimaryContrast(name, losses["base"] - losses[feature], bool(complete)))
    return contrasts


def benchmark_contrasts(monthly: pd.DataFrame) -> list[PrimaryContrast]:
    # The forecaster exports treatment minus N252 LOSS; improvement is its negative.
    return [
        PrimaryContrast(
            f"R|{target}|{currency}|{model}",
            -group.set_index("month")["paired_loss"],
            True,
        )
        for (target, currency, model), group in monthly.groupby(
            ["target", "currency", "treatment_model"], observed=True,
        )
    ]
