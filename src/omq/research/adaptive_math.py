"""Shared frozen moment, constraint and optimization definitions."""

from dataclasses import dataclass
from typing import override
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from omq.research.adaptive_types import ASSETS, GLOBAL, SECTORS, AdaptiveMarketBundle, Array

EQUITY = frozenset((*SECTORS, "SPY", "QQQ", "IWM", "EFA", "EEM"))
MVO_CERTIFICATES: list[tuple[str, float]] = []


@dataclass(slots=True)
class AdaptiveNumericalError(Exception):
    operation: str
    detail: str

    @override
    def __str__(self) -> str:
        return f"{self.operation}: {self.detail}"


@dataclass(frozen=True, slots=True)
class RiskMoments:
    indices: tuple[int, ...]
    mean21: Array
    covariance_daily: Array


def eligible_indices(
    bundle: AdaptiveMarketBundle, position: int, names: tuple[str, ...],
    history: int = 252,
) -> tuple[int, ...]:
    """Use complete past learning history; execution availability is separate."""
    if position + 1 < history:
        return ()
    return tuple(
        ASSETS.index(name) for name in names
        if np.isfinite(bundle.learning_krw[position - history + 1:position + 1, ASSETS.index(name)]).all()
    )


def common_moments(
    bundle: AdaptiveMarketBundle, position: int, names: tuple[str, ...] = GLOBAL,
) -> RiskMoments:
    indices = eligible_indices(bundle, position, names)
    if not indices:
        return RiskMoments((), np.empty(0), np.empty((0, 0)))
    history = bundle.learning_krw[position - 251:position + 1, list(indices)]
    weights = np.power(0.97, np.arange(251, -1, -1, dtype=float))
    weights /= weights.sum()
    centered = history - weights @ history
    covariance = (centered * weights[:, None]).T @ centered
    shrunk = 0.75 * covariance + 0.25 * np.diag(np.diag(covariance)) + 1e-10 * np.eye(len(indices))
    return RiskMoments(indices, np.clip(0.5 * 21 * history.mean(axis=0), -0.2, 0.2), shrunk)


def feasibility_guard(target: Array) -> Array:
    """Enforce capital/equity caps only, with cash in the final coordinate."""
    result = target.copy()
    qld, qqq = ASSETS.index("QLD"), ASSETS.index("QQQ")
    excess = max(0.0, float(result[qld]) - 0.5)
    result[qld] -= excess
    result[qqq] += excess
    equity = np.array([ASSETS.index(name) for name in ASSETS if name in EQUITY] + [qld])
    equivalent = float(result[equity].sum() + result[qld])
    if equivalent > 1.5:
        before = float(result[equity].sum())
        result[equity] *= 1.5 / equivalent
        result[-1] += before - float(result[equity].sum())
    return result


def expand_target(indices: tuple[int, ...], weights: Array) -> Array:
    """Expand named securities plus a final native-KRW cash coordinate."""
    full = np.zeros(len(ASSETS) + 1)
    full[list(indices)] = weights[:-1]
    full[-1] = weights[-1]
    return feasibility_guard(full)


def mean_variance_target(indices: tuple[int, ...], mean: Array, covariance: Array) -> Array:
    """Solve the preregistered21-session quadratic utility with explicit cash."""
    size = len(indices)
    expected = np.r_[mean, 0.0]
    risk = np.zeros((size + 1, size + 1))
    risk[:size, :size] = covariance
    exposure = np.array([
        2.0 if ASSETS[index] == "QLD" else float(ASSETS[index] in EQUITY)
        for index in indices
    ] + [0.0])
    initial = np.zeros(size + 1)
    initial[-1] = 1

    def objective(weights: Array) -> float:
        return float(-expected @ weights + 2 * weights @ risk @ weights + 1e-8 * weights @ weights)

    def derivative(weights: Array) -> Array:
        return -expected + 4 * risk @ weights + 2e-8 * weights

    solution = minimize(
        objective, initial, jac=derivative, method="SLSQP",
        bounds=[(0, 0.5 if ASSETS[index] == "QLD" else 1.0) for index in indices] + [(0, 1)],
        constraints=(
            {"type": "eq", "fun": lambda weights: weights.sum() - 1,
             "jac": lambda weights: np.ones(size + 1)},
            {"type": "ineq", "fun": lambda weights: 1.5 - exposure @ weights,
             "jac": lambda weights: -exposure},
        ),
        options={"maxiter": 500, "ftol": 1e-11},
    )
    weights: NDArray[np.float64] = np.asarray(solution.x, dtype=np.float64)
    if not np.isfinite(weights).all():
        raise AdaptiveNumericalError("mean_variance", str(solution.message))
    upper = np.array([0.5 if ASSETS[index] == "QLD" else 1.0 for index in indices] + [1.0])
    if (
        abs(float(weights.sum()) - 1) > 1e-8 or float(weights.min()) < -1e-8
        or exposure @ weights > 1.5 + 1e-8 or (weights > upper + 1e-8).any()
    ):
        raise AdaptiveNumericalError("mean_variance", "solver returned an infeasible target")
    weights = np.clip(weights, 0, 1)
    weights /= weights.sum()
    if not solution.success:
        # For this convex covariance QP on a subset of the unit simplex:
        # f(w)-f(w*) <= grad(f,w)'w - min_i grad(f,w)_i.
        # This certifies the ORIGINAL solve; no retry, new start or new tolerance.
        gradient = derivative(weights)
        gap = float(gradient @ weights - gradient.min())
        if not np.isfinite(gap) or gap > 1e-11:
            raise AdaptiveNumericalError("mean_variance", str(solution.message))
        MVO_CERTIFICATES.append((str(solution.message), gap))
        warnings.warn(
            "mean_variance: original solver output accepted by first-order certificate; no retry",
            RuntimeWarning, stacklevel=2,
        )
    return expand_target(indices, weights)


def fractional_es_loss(returns: Array, probability: float = 0.05) -> float:
    """Equal-mass lower-tail loss with partial boundary mass, not ceil averaging."""
    ordered = np.sort(returns)
    mass = probability * len(ordered)
    whole = int(np.floor(mass))
    tail = float(ordered[:whole].sum())
    if whole < len(ordered):
        tail += (mass - whole) * float(ordered[whole])
    return -tail / mass
