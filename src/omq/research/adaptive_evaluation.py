"""Frozen investor verdicts, independent windows and72-family inference."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.research.adaptive_registry import primary_identifiers
from omq.research.risk_program_inference import ComparisonPanel, InferenceInputError
from omq.research.valuation_predictability import holm


@dataclass(frozen=True, slots=True)
class InvestorMetrics:
    xirr: float
    vol: float
    mdd: float
    cvar95: float


def strict_goal(candidate: InvestorMetrics, spy: InvestorMetrics, qqq: InvestorMetrics) -> bool:
    """MDD and CVaR are signed negative native-return measures, not loss sizes."""
    return (
        candidate.xirr > qqq.xirr and candidate.vol < spy.vol
        and candidate.mdd > spy.mdd and candidate.cvar95 > spy.cvar95
    )


def evaluation_windows(first: str, last: str = "2025-12") -> tuple[tuple[str, str, int], ...]:
    months = pd.period_range(first, last, freq="M")
    return tuple(
        (str(months[start]), str(months[start + years * 12 - 1]), years)
        for years in (10, 15) for start in range(len(months) - years * 12 + 1)
    )


def family_evidence(panel: ComparisonPanel, block_months: int = 12) -> pd.DataFrame:
    """20,000 shared circular-block draws; no shorter failed prefixes promoted."""
    ids = primary_identifiers()
    months = pd.period_range("2000-01", "2025-12", freq="M").astype(str)
    values = np.asarray(panel.improvements, dtype=np.float64)
    if (
        panel.identifiers != ids or tuple(months) != panel.months
        or values.shape != (312, 72) or len(panel.completed) != 72
        or np.isinf(values).any() or block_months not in (6, 12, 24)
    ):
        raise InferenceInputError("Expected frozen312-month,72-comparison adaptive family")
    draws = 20_000
    rng = np.random.default_rng(20261003)
    starts = rng.integers(0, 312, (draws, (312 + block_months - 1) // block_months))
    indices = ((starts[:, :, None] + np.arange(block_months)) % 312).reshape(draws, -1)[:, :312]
    rows: list[dict[str, str | float | int | bool]] = []
    for column, identifier in enumerate(ids):
        observed = values[:, column]
        finite = np.isfinite(observed)
        row: dict[str, str | float | int | bool] = {
            "comparison": identifier, "complete": panel.completed[column],
            "months": int(finite.sum()), "block_months": block_months,
            "difference": float("nan"), "low": float("nan"), "high": float("nan"),
            "p_value": float("nan"), "adjustment_input": 1.0, "status": "unavailable",
        }
        # Full accounts must cover the whole calendar, including C-F warmup.
        if panel.completed[column] and finite.all():
            mean = float(observed.mean())
            means = observed[indices].mean(axis=1)
            low, high = np.quantile(means, (.025, .975))
            pvalue = (1 + np.count_nonzero(means - mean >= mean)) / (draws + 1)
            row.update(
                difference=mean, low=float(low), high=float(high),
                p_value=float(pvalue), adjustment_input=float(pvalue), status="observed",
            )
        rows.append(row)
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result["adjustment_input"])
    result["statistical_improvement"] = (
        result["status"].eq("observed") & result["difference"].gt(0) & result["p_holm"].lt(.05)
    )
    return result
