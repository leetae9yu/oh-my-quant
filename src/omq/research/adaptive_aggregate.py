"""Aggregate completed-account evidence without promoting missing/failed runs."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from omq.research.adaptive_contextual import CONTEXTS
from omq.research.adaptive_registry import Cadence, primary_identifiers, registered_policies
from omq.research.adaptive_replay import AccountCase, account_cases
from omq.research.risk_program_inference import ComparisonPanel, InferenceInputError


def account_names() -> tuple[str, ...]:
    candidates = registered_policies()
    return (
        "SPY", "QQQ",
        *(name for spec in candidates for name in (spec.name, replace(spec, control=True).name)),
        *(f"{context}_{cadence.value}" for context in CONTEXTS for cadence in Cadence),
    )


def load_accounts(directory: Path, *, require_complete: bool = True) -> pd.DataFrame:
    rows = []
    missing: list[str] = []
    for name in account_names():
        contextual = name.rsplit("_", 1)[0] in CONTEXTS
        for case in account_cases():
            if contextual and not case.full_sample:
                continue
            path = directory / name / f"{case.key}.json"
            if not path.exists():
                missing.append(f"{name}/{case.key}")
                continue
            record = json.loads(path.read_text())
            if record["status"] not in ("complete", "failed"):
                raise InferenceInputError(f"Nonterminal account marker: {path}")
            rows.append(record)
    if require_complete and missing:
        raise InferenceInputError(f"{len(missing)} account jobs remain; first={missing[0]}")
    return pd.DataFrame(rows)


def investor_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    keys = ["first", "last", "accounting"]
    metrics = ["xirr", "vol", "mdd", "cvar95"]
    candidates = records[~records.policy.isin(["SPY", "QQQ"])].copy()
    for baseline in ("SPY", "QQQ"):
        reference = records[records.policy.eq(baseline)][[*keys, "status", *metrics]]
        reference = reference.rename(columns={key: f"{baseline}_{key}" for key in ("status", *metrics)})
        candidates = candidates.merge(reference, on=keys, how="left", validate="many_to_one")
    finite = np.isfinite(candidates[[*metrics, *(f"SPY_{m}" for m in metrics), *(f"QQQ_{m}" for m in metrics)]].to_numpy(dtype=float)).all(axis=1)
    evaluated = (
        candidates.status.eq("complete") & candidates.SPY_status.eq("complete")
        & candidates.QQQ_status.eq("complete") & finite
    )
    candidates["return_margin"] = candidates.xirr - candidates.QQQ_xirr
    candidates["vol_reduction"] = candidates.SPY_vol - candidates.vol
    candidates["mdd_improvement"] = candidates.mdd - candidates.SPY_mdd
    candidates["cvar_improvement"] = candidates.cvar95 - candidates.SPY_cvar95
    margins = ["return_margin", "vol_reduction", "mdd_improvement", "cvar_improvement"]
    candidates["evaluated"] = evaluated
    candidates["strict_goal"] = evaluated & candidates[margins].gt(0).all(axis=1)
    candidates.loc[~evaluated, margins] = np.nan
    return candidates


def primary_panel(directory: Path, records: pd.DataFrame) -> ComparisonPanel:
    months = tuple(pd.period_range("2000-01", "2025-12", freq="M").astype(str))
    ids = primary_identifiers()
    values = np.full((312, 72), np.nan)
    completed: list[bool] = []
    full = records[
        records["first"].eq("2000-01") & records["last"].eq("2025-12")
        & records.accounting.eq("taxed")
    ]
    if not full.policy.is_unique:
        raise InferenceInputError("Duplicate primary account policy")
    full = full.set_index("policy")
    key = AccountCase("2000-01", "2025-12").key
    pairs = []
    for identifier in ids:
        if identifier.endswith("-W"):
            model, comparison = identifier.rsplit("_", 1)
            left = f"{model}_{comparison[0]}"
            right = f"{model}_W"
        else:
            left, right = identifier, f"C_{identifier}"
        pairs.append((left, right))
    for column, (left, right) in enumerate(pairs):
        available = (
            left in full.index and right in full.index
            and full.loc[left, "status"] == "complete" and full.loc[right, "status"] == "complete"
        )
        completed.append(bool(available))
        if not available:
            continue
        series = []
        for name in (left, right):
            monthly = pd.read_csv(directory / name / f"{key}.monthly.csv", index_col=0).iloc[:, 0]
            if tuple(monthly.index.astype(str)) != months or not np.isfinite(monthly.to_numpy(dtype=float)).all():
                raise InferenceInputError(f"Complete primary account has an invalid calendar: {name}")
            series.append(monthly.to_numpy(dtype=float))
        values[:, column] = series[0] - series[1]
    return ComparisonPanel(months, ids, values, tuple(completed))
