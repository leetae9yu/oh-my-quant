"""Fixed-family diagnostics for the next three economic mechanisms."""

from dataclasses import dataclass
from typing import Final, override

import numpy as np
from numpy.typing import NDArray

PRIMARY_PAIRS: Final = (("H1", "M01", "M00"), ("H2", "K1", "K0"), ("H3", "V2", "V1"))
ECONOMIC_PAIRS: Final = (*PRIMARY_PAIRS, ("H1_mean_removal", "M01", "M11"), ("H3_static", "V2", "V0"))


@dataclass(frozen=True, slots=True)
class ReturnEvidence:
    difference: float
    low: float
    high: float
    p_value: float
    observations: int


@dataclass(frozen=True, slots=True)
class EvidenceInputError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def return_evidence(differences: NDArray[np.float64]) -> ReturnEvidence:
    """One-sided positive log-return advantage; fixed 12-month circular blocks."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or len(values) < 24 or not np.isfinite(values).all():
        raise EvidenceInputError("Require at least 24 consecutive finite monthly differences")
    observed = float(values.mean())
    rng = np.random.default_rng(20261003)
    starts = rng.integers(0, len(values), size=(2000, (len(values) + 11) // 12))
    indices = ((starts[:, :, None] + np.arange(12)) % len(values)).reshape(2000, -1)
    means = values[indices[:, :len(values)]].mean(axis=1)
    interval: NDArray[np.float64] = np.quantile(means, [0.025, 0.975])
    p = (1 + int(np.count_nonzero(means - observed >= observed))) / 2001
    return ReturnEvidence(observed, float(interval[0]), float(interval[1]), p, len(values))


def adjust_primary(p_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Holm family remains three even if a mechanism cannot produce a policy."""
    values = np.asarray(p_values, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise EvidenceInputError("Require exactly three finite probabilities")
    order = np.argsort(values)
    adjusted = np.empty(3)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(3, 0, -1)))
    return adjusted
