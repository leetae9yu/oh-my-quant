"""Moment-matched scenarios for the preregistered risk-model program."""

from dataclasses import dataclass
from typing import override

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ScenarioInputError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def _matrix_root(matrix: Array, *, inverse: bool) -> Array:
    symmetric = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(symmetric)
    tolerance = max(1e-14, float(np.max(np.abs(values))) * 1e-12)
    if not np.isfinite(values).all() or float(values.min()) < -tolerance:
        raise ScenarioInputError("scenario covariance must be positive semidefinite")
    positive = values > tolerance
    powers = np.zeros_like(values)
    powers[positive] = (
        1 / np.sqrt(values[positive])
        if inverse
        else np.sqrt(values[positive])
    )
    return (vectors * powers) @ vectors.T


def moment_match(origin: Array, target_mean: Array, target_covariance: Array) -> Array:
    """Transform an origin sample to exact requested sample moments."""
    if origin.ndim != 2 or len(origin) < 2:
        raise ScenarioInputError("scenario origin must contain at least two rows")
    assets = origin.shape[1]
    if target_mean.shape != (assets,) or target_covariance.shape != (assets, assets):
        raise ScenarioInputError("scenario target dimensions do not match origin")
    if not np.isfinite(
        np.concatenate((origin.ravel(), target_mean, target_covariance.ravel()))
    ).all():
        raise ScenarioInputError("scenario inputs must be finite")
    centered = origin - origin.mean(axis=0)
    origin_covariance = np.cov(centered, rowvar=False, ddof=1)
    whitened = centered @ _matrix_root(origin_covariance, inverse=True)
    matched = whitened @ _matrix_root(target_covariance, inverse=False) + target_mean
    if not np.allclose(matched.mean(axis=0), target_mean, atol=1e-11):
        raise ScenarioInputError("scenario mean matching failed")
    if not np.allclose(
        np.cov(matched, rowvar=False, ddof=1), target_covariance, atol=1e-11
    ):
        raise ScenarioInputError("scenario covariance matching failed")
    return np.asarray(matched, dtype=np.float64)


def gaussian_scenarios(
    rows: int,
    target_mean: Array,
    target_covariance: Array,
    *,
    seed: int,
) -> Array:
    """Generate deterministic Gaussian-origin scenarios with exact moments."""
    if rows < 2:
        raise ScenarioInputError("Gaussian scenario count must be at least two")
    origin = np.random.default_rng(seed).standard_normal((rows, len(target_mean)))
    return moment_match(origin, target_mean, target_covariance)


def empirical_es_loss(returns: Array, *, tail_probability: float = 0.05) -> float:
    """Return equal-weight empirical expected shortfall as a positive loss."""
    if returns.ndim != 1 or len(returns) == 0 or not np.isfinite(returns).all():
        raise ScenarioInputError("ES returns must be a finite nonempty vector")
    if not 0 < tail_probability <= 1:
        raise ScenarioInputError("ES tail probability must lie in (0, 1]")
    tail_rows = max(1, int(np.ceil(tail_probability * len(returns))))
    return float(-np.sort(returns)[:tail_rows].mean())
