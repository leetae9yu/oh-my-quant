"""Paired, dependence-aware evidence for the two preregistered forecast treatments."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.research.valuation_predictability import holm


@dataclass(frozen=True, slots=True)
class LossEvidence:
    difference: float
    low: float
    high: float
    p_value: float
    observations: int


def paired_evidence(losses: NDArray[np.float64]) -> LossEvidence:
    """Calendar-block bootstrap, retaining missing months rather than closing gaps."""
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or np.isfinite(values).sum() < 2:
        raise ValueError("Paired evidence requires at least two observed months")
    observed = float(np.nanmean(values))
    rng = np.random.default_rng(20261002)
    blocks = (len(values) + 11) // 12
    starts = rng.integers(0, len(values), size=(2000, blocks))
    positions = ((starts[:, :, None] + np.arange(12)) % len(values)).reshape(2000, -1)
    samples = values[positions[:, :len(values)]]
    if np.isnan(samples).all(axis=1).any():
        raise ValueError("Sparse calendar cannot support the registered block bootstrap")
    means = np.nanmean(samples, axis=1)
    interval = np.quantile(means, [0.025, 0.975])
    # H0 mean difference zero; lower loss than the comparator is the alternative.
    null_means = np.nanmean(samples - observed, axis=1)
    p_value = (1 + int(np.count_nonzero(null_means <= observed))) / 2001
    return LossEvidence(observed, float(interval[0]), float(interval[1]), p_value,
                        int(np.isfinite(values).sum()))


def stage_decisions(primary: pd.DataFrame) -> pd.DataFrame:
    """Keep the registered two-test family even when only one treatment looks useful."""
    if set(primary["family"]) != {"A", "C"} or len(primary) != 2:
        raise ValueError("Both preregistered forecast families must be reported")
    result = primary.copy()
    result["p_holm"] = holm(result["p_value"]).to_numpy()
    result["pass"] = (
        (result["difference"] < 0)
        & (result["p_holm"] < 0.05)
        & result["block_consistency"].eq(True)
        & result["useful_vs_baseline"].eq(True)
    )
    return result
