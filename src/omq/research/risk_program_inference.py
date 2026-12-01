"""Synchronous calendar inference for the amended 57-comparison family."""

from dataclasses import dataclass
from typing import Final, override

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.research.valuation_predictability import holm

Array = NDArray[np.float64]
PROGRAM_IDS: Final = tuple(f"{group}{number}" for group in "ABCDE" for number in (1, 2, 3)) + ("F1", "F2")
BENCHMARK_IDS: Final = tuple(
    f"R|{asset}|{currency}|{model}"
    for asset in ("SPY", "QQQ", "GLD", "BIL")
    for currency in ("USD", "KRW")
    for model in ("T252", "HS252", "EN94", "ET94", "FHS94")
)
PRIMARY_IDS: Final = PROGRAM_IDS + BENCHMARK_IDS
PORTFOLIO_PAIRS: Final = (
    ("A1", "A1_full", "A1_diag"), ("A2", "A2_trend", "A2_static"),
    ("A3", "A3_es", "A3_var"), ("B1", "B1_uncertain", "B1_plugin"),
    ("B2", "B2_adapt", "B2_fixed"), ("B3", "B3_empirical", "B3_gauss"),
    ("C1", "C1_KRW", "C1_BIL"), ("C2", "C2_timing", "C2_constant"),
    ("C3", "C3_joint", "C3_independent"), ("D1", "D1_inventory", "D0_target"),
    ("D2", "D2_tax", "D1_inventory"), ("D3", "D3_settlement", "D2_tax"),
    ("F1", "F_expanded_monthly", "F_base_monthly"),
    ("F2", "F_expanded_weekly", "F_expanded_monthly"),
)


@dataclass(frozen=True, slots=True)
class InferenceInputError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class ComparisonPanel:
    months: tuple[str, ...]
    identifiers: tuple[str, ...]
    improvements: Array
    completed: tuple[bool, ...]


def synchronous_evidence(panel: ComparisonPanel, block_months: int = 12) -> pd.DataFrame:
    """One resampling matrix across targets; positive improvement is the alternative."""
    values = np.asarray(panel.improvements, dtype=float)
    if values.shape != (len(panel.months), len(panel.identifiers)):
        raise InferenceInputError("comparison dimensions do not match labels")
    if len(set(panel.identifiers)) != len(panel.identifiers):
        raise InferenceInputError("comparison identifiers must be unique")
    months = pd.PeriodIndex(panel.months, freq="M")
    if len(months) < 24 or not months.equals(pd.period_range(months[0], months[-1], freq="M")):
        raise InferenceInputError("at least 24 consecutive calendar months are required")
    if len(panel.completed) != values.shape[1] or block_months <= 0:
        raise InferenceInputError("completion flags or block size are invalid")
    if np.isinf(values).any():
        raise InferenceInputError("infinite improvements are invalid, not missing observations")
    rng = np.random.default_rng(20261004)
    starts = rng.integers(0, len(months), size=(2000, (len(months) + block_months - 1) // block_months))
    indices = ((starts[:, :, None] + np.arange(block_months)) % len(months)).reshape(2000, -1)
    indices = indices[:, :len(months)]
    rows: list[dict[str, str | float | int | bool]] = []
    for column, identifier in enumerate(panel.identifiers):
        observed = values[:, column]
        finite = np.isfinite(observed)
        row: dict[str, str | float | int | bool] = {
            "comparison": identifier, "months": int(finite.sum()), "calendar_months": len(months),
            "block_months": block_months, "complete_run": panel.completed[column],
            "status": "unavailable", "difference": float("nan"), "low": float("nan"),
            "high": float("nan"), "p_value": float("nan"), "adjustment_input": 1.0,
        }
        if not panel.completed[column] or finite.sum() < 24:
            rows.append(row)
            continue
        samples = observed[indices]
        counts = np.isfinite(samples).sum(axis=1)
        if (counts == 0).any():
            row["status"] = "sparse_calendar"
            rows.append(row)
            continue
        mean = float(observed[finite].mean())
        means = np.nansum(samples, axis=1) / counts
        interval = np.quantile(means, [0.025, 0.975])
        p_value = (1 + int(np.count_nonzero(means - mean >= mean))) / 2001
        row.update({
            "status": "observed", "difference": mean, "low": float(interval[0]),
            "high": float(interval[1]), "p_value": p_value, "adjustment_input": p_value,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def adjust_registered_family(evidence: pd.DataFrame) -> pd.DataFrame:
    """Unavailable comparisons retain the family size without fabricated observed p-values."""
    if len(evidence) != len(PRIMARY_IDS) or set(evidence.comparison) != set(PRIMARY_IDS):
        raise InferenceInputError("the full amended 57-comparison family is required")
    result = evidence.copy()
    result["p_holm"] = holm(result["adjustment_input"])
    result["statistical_improvement"] = (
        result.status.eq("observed") & (result.difference > 0) & (result.p_holm < 0.05)
    )
    return result
