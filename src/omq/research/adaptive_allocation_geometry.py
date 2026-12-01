"""Deterministic allocation geometry for the frozen market-only models."""

import numpy as np
from scipy.optimize import minimize

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array


def allocation_indices(
    bundle: AdaptiveMarketBundle, t: int, names: tuple[str, ...], history: int,
    *, usd: bool = False, actual: tuple[str, ...] = (),
) -> tuple[int, ...]:
    """Accept leading unavailable history, but never hide an interior data defect."""
    if t + 1 < history:
        return ()
    values = bundle.learning_usd if usd else bundle.learning_krw
    result: list[int] = []
    for name in names:
        j = ASSETS.index(name)
        window = values[t - history + 1:t + 1, j]
        valid = np.isfinite(window)
        if not valid.all():
            observed = np.flatnonzero(np.isfinite(values[:t + 1, j]))
            if len(observed):
                missing = np.flatnonzero(~valid) + t - history + 1
                actual_start = bundle.actual_mask[:, j]
                transitions = actual_start[missing] & (
                    (missing == 0) | ~actual_start[np.maximum(missing - 1, 0)]
                )
                if ((missing > observed[0]) & ~transitions).any():
                    raise AdaptiveNumericalError("history", f"{name}: interior missing return at {t}")
            continue
        if (window <= -1).any():
            raise AdaptiveNumericalError("history", f"{name}: invalid gross return at {t}")
        if name in actual and not bundle.actual_mask[t - history + 1:t + 1, j].all():
            continue
        result.append(j)
    return tuple(result)


def sector_regression(market: Array, sectors: Array) -> tuple[Array, Array]:
    """Unpenalized intercept, slope ridge scaled by population market variance."""
    centered = market - market.mean()
    variance = float(centered @ centered / len(market))
    covariance = centered @ (sectors - sectors.mean(axis=0)) / len(market)
    # In a constant-market window beta is unidentified; the minimum-norm fit is 0.
    beta = covariance / (1.01 * variance) if variance > 0 else np.zeros(sectors.shape[1])
    return sectors.mean(axis=0) - beta * market.mean(), beta


def sector_scores(
    market: Array, sectors: Array, alpha: Array, beta: Array,
) -> tuple[Array, Array, Array]:
    adjusted = sectors - market[:, None] * beta
    momentum = adjusted[:-21].sum(axis=0) / (
        np.sqrt(231) * np.maximum(adjusted.std(axis=0), 0.0001)
    )
    raw = sectors[:-21].sum(axis=0) / (
        np.sqrt(231) * np.maximum(sectors.std(axis=0), 0.0001)
    )
    residual = adjusted - alpha
    reversal = -residual[-5:].sum(axis=0) / (
        np.sqrt(5) * np.maximum(residual[-63:].std(axis=0), 0.0001)
    )
    return momentum, raw, reversal


def hierarchy_order(covariance: Array, names: tuple[str, ...]) -> tuple[int, ...]:
    """Single linkage with lexical merge ties and lexical child orientation."""
    sd = np.sqrt(np.diag(covariance))
    distance = np.sqrt(np.maximum(0, (1 - covariance / np.outer(sd, sd)) / 2))
    clusters: list[tuple[int, ...]] = [(i,) for i in sorted(range(len(names)), key=lambda i: names[i])]
    while len(clusters) > 1:
        candidates = [
            (float(distance[np.ix_(left, right)].min()),
             tuple(sorted(names[i] for i in left)), tuple(sorted(names[i] for i in right)),
             a, b)
            for a, left in enumerate(clusters)
            for b, right in enumerate(clusters) if a < b
        ]
        _, _, _, a, b = min(candidates)
        left, right = clusters[a], clusters[b]
        if min(names[i] for i in right) < min(names[i] for i in left):
            left, right = right, left
        clusters = [c for j, c in enumerate(clusters) if j not in (a, b)]
        clusters.append(left + right)
        clusters.sort(key=lambda c: tuple(sorted(names[i] for i in c)))
    return clusters[0]


def hierarchical_weights(covariance: Array, names: tuple[str, ...]) -> Array:
    weights = np.ones(len(names))
    pending = [hierarchy_order(covariance, names)]
    while pending:
        cluster = pending.pop()
        if len(cluster) == 1:
            continue
        left, right = cluster[:len(cluster) // 2], cluster[len(cluster) // 2:]
        variances: list[float] = []
        for child in (left, right):
            sub = covariance[np.ix_(child, child)]
            inverse = 1 / np.diag(sub)
            inverse /= inverse.sum()
            variances.append(float(inverse @ sub @ inverse))
        fraction = variances[1] / sum(variances)
        weights[list(left)] *= fraction
        weights[list(right)] *= 1 - fraction
        pending.extend((left, right))
    return weights / weights.sum()


def erc_weights(covariance: Array) -> Array:
    """Solve the full-covariance log-barrier risk-budgeting objective."""
    n = len(covariance)
    # x=y/sqrt(scale) changes the objective only by an additive constant.
    scale = float(np.diag(covariance).mean())
    scaled = covariance / scale

    def objective(y: Array) -> float:
        return float(0.5 * y @ scaled @ y - np.log(y).mean())

    def derivative(y: Array) -> Array:
        return scaled @ y - 1 / (n * y)

    result = minimize(
        objective, np.full(n, 1 / np.sqrt(n)), jac=derivative,
        bounds=[(1e-12, None)] * n, method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    weights = np.asarray(result.x, dtype=np.float64)
    if not result.success or not np.isfinite(weights).all() or (weights <= 0).any():
        raise AdaptiveNumericalError("ERC", str(result.message))
    return weights / weights.sum()


def simplex_quadratic(covariance: Array, linear: Array, total: float = 1) -> Array:
    """Minimize w'Cw+linear'w on a fixed nonnegative security sleeve."""
    n = len(linear)
    scale = max(float(np.max(np.abs(covariance))), float(np.max(np.abs(linear))), 1e-10)
    result = minimize(
        lambda w: float((w @ covariance @ w + linear @ w) / scale),
        np.full(n, total / n),
        jac=lambda w: (2 * covariance @ w + linear) / scale,
        bounds=[(0, total)] * n, method="SLSQP",
        constraints=({"type": "eq", "fun": lambda w: w.sum() - total,
                      "jac": lambda w: np.ones(n)},),
        options={"maxiter": 500, "ftol": 1e-12},
    )
    weights = np.asarray(result.x, dtype=np.float64)
    if (
        not result.success or not np.isfinite(weights).all()
        or abs(float(weights.sum()) - total) > 1e-8 or weights.min() < -1e-8
    ):
        raise AdaptiveNumericalError("simplex quadratic", str(result.message))
    weights = np.maximum(weights, 0)
    return total * weights / weights.sum()
