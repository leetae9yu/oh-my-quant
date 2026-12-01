"""VaR and ES calibration diagnostics for the frozen risk benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import xlogy
from scipy.stats import beta, binomtest, chi2

Array = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class RiskCalibrationError(ValueError):
    """Invalid aligned input at the calibration boundary."""

    detail: str

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True, slots=True)
class CoverageDiagnostics:
    """Coverage, tie, sparsity, and Christoffersen diagnostic record."""

    observations: int
    exceptions_strict: int
    exceptions_inclusive: int
    ties: int
    exception_rate_strict: float
    exception_rate_inclusive: float
    kupiec_lr: float
    kupiec_p_value: float
    independence_lr: float
    independence_p_value: float
    conditional_coverage_lr: float
    conditional_coverage_p_value: float
    transitions_00: int
    transitions_01: int
    transitions_10: int
    transitions_11: int
    sparse_counts: bool
    ties_present: bool
    bernoulli_test_valid: bool
    binomial_exact_p_value: float
    strict_ci_low: float
    strict_ci_high: float
    inclusive_ci_low: float
    inclusive_ci_high: float


@dataclass(frozen=True, slots=True)
class OffsetSensitivity:
    """Registered non-overlap result and all horizon start-offset rates."""

    primary_offset: int
    primary_rate: float
    minimum_rate: float
    maximum_rate: float
    offset_rates: tuple[float, ...]


def _log_bernoulli(successes: int, observations: int, probability: float) -> float:
    return float(
        xlogy(successes, probability)
        + xlogy(observations - successes, 1 - probability)
    )


def _transition_counts(exceptions: BoolArray) -> tuple[int, int, int, int]:
    previous = exceptions[:-1]
    current = exceptions[1:]
    return (
        int(np.count_nonzero(~previous & ~current)),
        int(np.count_nonzero(~previous & current)),
        int(np.count_nonzero(previous & ~current)),
        int(np.count_nonzero(previous & current)),
    )


def _coverage_interval(hits: int, observations: int) -> tuple[float, float]:
    """Clopper-Pearson marginal interval; dependence limitations remain explicit."""
    low = 0.0 if hits == 0 else float(beta.ppf(0.025, hits, observations - hits + 1))
    high = 1.0 if hits == observations else float(beta.ppf(0.975, hits + 1, observations - hits))
    return low, high


def coverage_diagnostics(y: Array, q: Array, alpha: float) -> CoverageDiagnostics:
    """Compute strict/inclusive coverage and finite boundary-safe LR tests."""
    values = np.asarray(y, dtype=np.float64)
    quantiles = np.asarray(q, dtype=np.float64)
    if (
        values.ndim != 1
        or quantiles.shape != values.shape
        or len(values) == 0
        or not np.isfinite(values).all()
        or not np.isfinite(quantiles).all()
        or not 0 < alpha < 0.5
    ):
        raise RiskCalibrationError(
            "coverage inputs must be finite aligned vectors and valid alpha"
        )
    strict = values < quantiles
    inclusive = values <= quantiles
    ties = int(np.count_nonzero(values == quantiles))
    count = len(values)
    exceptions = int(np.count_nonzero(inclusive))
    fitted = exceptions / count
    kupiec = 2 * (
        _log_bernoulli(exceptions, count, fitted)
        - _log_bernoulli(exceptions, count, alpha)
    )
    n00, n01, n10, n11 = _transition_counts(inclusive)
    transitions = n00 + n01 + n10 + n11
    if transitions:
        null_probability = (n01 + n11) / transitions
        null_log = _log_bernoulli(n01 + n11, transitions, null_probability)
        row0 = n00 + n01
        row1 = n10 + n11
        alternative_log = (
            _log_bernoulli(n01, row0, n01 / row0) if row0 else 0.0
        ) + (_log_bernoulli(n11, row1, n11 / row1) if row1 else 0.0)
        independence = max(0.0, 2 * (alternative_log - null_log))
    else:
        independence = float("nan")
    conditional = kupiec + independence
    sparse = min(exceptions, count - exceptions) < 5
    valid_test = ties == 0 and not sparse
    strict_count = int(np.count_nonzero(strict))
    strict_interval = _coverage_interval(strict_count, count)
    inclusive_interval = _coverage_interval(exceptions, count)
    return CoverageDiagnostics(
        count,
        strict_count,
        exceptions,
        ties,
        float(strict.mean()),
        float(inclusive.mean()),
        kupiec,
        float(chi2.sf(kupiec, 1)) if valid_test else float("nan"),
        independence,
        float(chi2.sf(independence, 1)) if valid_test else float("nan"),
        conditional,
        float(chi2.sf(conditional, 2)) if valid_test else float("nan"),
        n00,
        n01,
        n10,
        n11,
        sparse,
        ties > 0,
        valid_test,
        float(binomtest(exceptions, count, alpha).pvalue) if ties == 0 else float("nan"),
        strict_interval[0],
        strict_interval[1],
        inclusive_interval[0],
        inclusive_interval[1],
    )


def es_calibration_moment(y: Array, q: Array, e: Array, alpha: float) -> float:
    """Return mean[e-q+max(q-y,0)/alpha] on aligned observations."""
    values = np.asarray(y, dtype=np.float64)
    quantiles = np.asarray(q, dtype=np.float64)
    expected_shortfall = np.asarray(e, dtype=np.float64)
    if (
        values.ndim != 1
        or quantiles.shape != values.shape
        or expected_shortfall.shape != values.shape
        or not 0 < alpha < 0.5
    ):
        raise RiskCalibrationError(
            "ES calibration inputs must be aligned and alpha valid"
        )
    return float(
        np.mean(
            expected_shortfall
            - quantiles
            + np.maximum(quantiles - values, 0)
            / alpha
        )
    )


def nonoverlap_sensitivity(
    y: Array,
    q: Array,
    horizon: int,
    origin_indices: NDArray[np.int64] | None = None,
) -> OffsetSensitivity:
    """Report first-origin non-overlap coverage and all remaining offsets."""
    values = np.asarray(y, dtype=np.float64)
    quantiles = np.asarray(q, dtype=np.float64)
    indices = np.arange(len(values)) if origin_indices is None else np.asarray(origin_indices)
    if (
        values.ndim != 1
        or quantiles.shape != values.shape
        or horizon < 1
        or len(values) < horizon
        or indices.shape != values.shape
    ):
        raise RiskCalibrationError(
            "non-overlap inputs must be aligned and cover one horizon"
        )
    rates = tuple(
        float(np.mean(values[indices % horizon == offset] <= quantiles[indices % horizon == offset]))
        for offset in range(horizon)
        if np.any(indices % horizon == offset)
    )
    return OffsetSensitivity(0, rates[0], min(rates), max(rates), rates)
