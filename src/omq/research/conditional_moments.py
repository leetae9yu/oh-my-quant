"""Causal holding-period samples and preregistered B0/B1 moments."""

from dataclasses import dataclass
from typing import Final, override

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.research.conditional_inputs import HoldingPanel

Array = NDArray[np.float64]
SHRINKAGE_OBSERVATIONS: Final = 60.0


@dataclass(frozen=True, slots=True)
class InsufficientHistoryError(Exception):
    available: int
    required: int

    @override
    def __str__(self) -> str:
        return (
            f"conditional allocator has {self.available} matured labels; "
            f"{self.required} required"
        )


@dataclass(frozen=True, slots=True)
class MomentInputError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class HistoryWindow:
    returns: pd.DataFrame
    probabilities: pd.DataFrame


@dataclass(frozen=True, slots=True)
class Moments:
    mean: Array
    covariance: Array


@dataclass(frozen=True, slots=True)
class ConditionalMoments:
    mixture: Moments
    state_means: Array
    state_covariances: Array
    effective_samples: Array


def matured_window(
    panel: HoldingPanel,
    probabilities: pd.DataFrame,
    funding: pd.Timestamp,
    observations: int = 120,
) -> HistoryWindow:
    """Select only labels ending strictly before funding, then take the latest."""
    matured = np.flatnonzero(
        np.asarray(panel.label_end < funding, dtype=np.bool_)
    )
    if len(matured) < observations:
        raise InsufficientHistoryError(len(matured), observations)
    positions = matured[-observations:]
    returns = panel.returns.iloc[positions].copy()
    aligned = probabilities.reindex(returns.index)
    values = returns.to_numpy(dtype=float)
    probability_values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise MomentInputError("matured holding returns must be finite")
    if not np.isfinite(probability_values).all():
        raise MomentInputError("decision probabilities do not cover matured labels")
    if not np.allclose(probability_values.sum(axis=1), 1.0):
        raise MomentInputError("decision probabilities must sum to one")
    return HistoryWindow(returns, aligned.copy())


def unconditional_moments(
    returns: pd.DataFrame,
    shrinkage_observations: float = SHRINKAGE_OBSERVATIONS,
) -> Moments:
    """Shrink excess means toward BIL and covariance halfway to diagonal."""
    values = returns.to_numpy(dtype=float)
    if len(values) < 2 or "BIL" not in returns.columns:
        raise MomentInputError("B0 moments require two rows and a BIL column")
    sample_mean = values.mean(axis=0)
    bil_mean = float(sample_mean[returns.columns.get_loc("BIL")])
    strength = len(values) / (len(values) + shrinkage_observations)
    mean = bil_mean + strength * (sample_mean - bil_mean)
    sample_covariance = np.cov(values, rowvar=False, ddof=1)
    covariance = 0.5 * (
        sample_covariance + np.diag(np.diag(sample_covariance))
    )
    return Moments(mean, covariance)


def conditional_moments(
    history: HistoryWindow,
    current_probabilities: Array,
    baseline: Moments | None = None,
    shrinkage_observations: float = SHRINKAGE_OBSERVATIONS,
) -> ConditionalMoments:
    """Shrink probability-weighted state moments to B0, then mix by current state."""
    returns = history.returns.to_numpy(dtype=float)
    probabilities = history.probabilities.to_numpy(dtype=float)
    states = probabilities.shape[1]
    if current_probabilities.shape != (states,):
        raise MomentInputError("current probabilities have the wrong state count")
    if not np.isfinite(current_probabilities).all() or not np.isclose(
        current_probabilities.sum(), 1.0
    ):
        raise MomentInputError("current probabilities must be a distribution")
    base = unconditional_moments(history.returns) if baseline is None else baseline
    state_means = np.empty((states, returns.shape[1]))
    state_covariances = np.empty((states, returns.shape[1], returns.shape[1]))
    effective_samples = np.empty(states)
    for state in range(states):
        weights = probabilities[:, state]
        total = float(weights.sum())
        squares = float(weights @ weights)
        effective = total * total / squares
        raw_mean = weights @ returns / total
        centered = returns - raw_mean
        denominator = total - squares / total
        if denominator <= 0:
            raise MomentInputError(f"state {state} weighted covariance is undefined")
        raw_covariance = (centered * weights[:, None]).T @ centered / denominator
        strength = effective / (effective + shrinkage_observations)
        state_means[state] = strength * raw_mean + (1 - strength) * base.mean
        state_covariances[state] = (
            strength * raw_covariance + (1 - strength) * base.covariance
        )
        effective_samples[state] = effective
    mixture_mean = current_probabilities @ state_means
    mixture_covariance = np.zeros_like(base.covariance)
    for state, probability in enumerate(current_probabilities):
        difference = state_means[state] - mixture_mean
        mixture_covariance += probability * (
            state_covariances[state] + np.outer(difference, difference)
        )
    return ConditionalMoments(
        Moments(mixture_mean, mixture_covariance),
        state_means,
        state_covariances,
        effective_samples,
    )
