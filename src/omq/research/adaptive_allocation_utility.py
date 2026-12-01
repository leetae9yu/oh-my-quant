"""Scenario growth utilities and the bounded historical drawdown lattice."""

from itertools import combinations
from typing import Literal, assert_never

import numpy as np
from scipy.optimize import brentq, minimize

from omq.research.adaptive_allocation_geometry import allocation_indices
from omq.research.adaptive_math import (
    EQUITY, AdaptiveNumericalError, common_moments, expand_target, fractional_es_loss,
)
from omq.research.adaptive_types import (
    ASSETS, GLOBAL, LEVERAGED, AdaptiveMarketBundle, Array, Mask, PreparedSignals,
)


def kl_worst_mean(utility: Array, radius: float) -> tuple[float, Array]:
    """Solve the scalar convex KL dual; return its tilted envelope gradient.

    The minimized dual is eta*log(mean(exp(-utility/eta)))+eta*radius.
    Its derivative is radius-KL(v||uniform). Radius zero is the exact limit.
    """
    n = len(utility)
    if radius == 0:
        return float(utility.mean()), np.full(n, 1 / n)
    centered = utility - utility.min()
    minima = centered == 0
    if radius >= np.log(n / int(minima.sum())):
        probability = minima.astype(np.float64) / minima.sum()
        return float(utility.min()), probability
    spread = float(centered.max())

    def tilted(eta: float) -> tuple[Array, float]:
        logits = -centered / eta
        log_probability = logits - np.logaddexp.reduce(logits)
        probability = np.exp(log_probability)
        divergence = float(probability @ (log_probability + np.log(n)))
        return probability, divergence

    upper = spread
    while tilted(upper)[1] > radius:
        upper *= 2
    eta, result = brentq(lambda value: tilted(value)[1] - radius, spread * 1e-12, upper,
                        xtol=max(spread * 1e-13, 1e-15), maxiter=500, full_output=True)
    if not result.converged:
        raise AdaptiveNumericalError("KL dual", "root solver did not converge")
    probability, _ = tilted(eta)
    return float(probability @ utility), probability


def growth_target(
    indices: tuple[int, ...], scenarios: Array, *, radius: float = 0,
    downside: bool = False,
) -> Array:
    """Single fixed-start concave solve including cash, caps, and log domain."""
    returns = np.column_stack((scenarios, np.zeros(len(scenarios))))
    size = returns.shape[1]
    exposure = np.array([
        2. if ASSETS[j] == "QLD" else float(ASSETS[j] in EQUITY) for j in indices
    ] + [0.])

    def objective(w: Array) -> tuple[float, Array]:
        portfolio = returns @ w
        wealth = 1 + portfolio
        if (wealth <= 0).any():
            raise AdaptiveNumericalError("growth utility", "optimizer left log domain")
        value, probability = kl_worst_mean(np.log(wealth), radius)
        gradient = (probability / wealth) @ returns
        if downside:
            negative = np.minimum(portfolio, 0)
            value -= .5 * float(np.mean(negative ** 2))
            gradient -= negative @ returns / len(returns)
        return -value + 1e-8 * float(w @ w), -gradient + 2e-8 * w

    result = minimize(
        objective, np.full(size, 1 / size), jac=True, method="SLSQP",
        bounds=[(0, .5 if ASSETS[j] == "QLD" else 1) for j in indices] + [(0, 1)],
        constraints=(
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(size)},
            {"type": "ineq", "fun": lambda w: 1.5 - exposure @ w, "jac": lambda w: -exposure},
            {"type": "ineq", "fun": lambda w: 1 + returns @ w - 1e-6, "jac": lambda w: returns},
        ),
        options={"maxiter": 500, "ftol": 1e-11},
    )
    weights = np.asarray(result.x, dtype=np.float64)
    if (
        not result.success or not np.isfinite(weights).all()
        or abs(float(weights.sum()) - 1) > 1e-8 or weights.min() < -1e-8
        or exposure @ weights > 1.5 + 1e-8
        or (1 + returns @ weights < 1e-6 - 1e-8).any()
        or any(weights[k] > .5 + 1e-8 for k, j in enumerate(indices) if ASSETS[j] == "QLD")
    ):
        raise AdaptiveNumericalError("growth utility", str(result.message))
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    return expand_target(indices, weights)


def simplex_lattice(size: int) -> Array:
    """Stars and bars, exactly 10,626 points for five .05 coordinates."""
    rows = [
        np.diff((-1, *bars, 20 + size - 1)) - 1
        for bars in combinations(range(20 + size - 1), size - 1)
    ]
    return np.asarray(rows, dtype=np.float64) / 20


def path_drawdown(wealth: Array) -> Array:
    """Path axis is penultimate; initial wealth one participates in every peak."""
    peaks = np.maximum.accumulate(np.maximum(wealth, 1), axis=-2)
    return np.max(1 - wealth / peaks, axis=-2)


def drawdown_lattice(
    indices: tuple[int, ...], history: Array, spy: Array, covariance: Array,
) -> tuple[Array, Array, float, float, float]:
    """Bound working scenario tensors to 256 lattice portfolios at a time."""
    grid = simplex_lattice(len(indices) + 1)
    paths = np.cumprod(1 + history.reshape(36, 21, len(indices)), axis=1)
    paths = np.concatenate((paths, np.ones((36, 21, 1))), axis=2)
    spy_paths = np.cumprod(1 + spy.reshape(36, 21, 1), axis=1)
    budget = .9 * fractional_es_loss(-path_drawdown(spy_paths)[:, 0], .1)
    means = grid @ (paths[:, -1].mean(axis=0) - 1)
    variances = np.einsum("bi,ij,bj->b", grid[:, :-1], covariance, grid[:, :-1])
    risks = np.empty(len(grid))
    for start in range(0, len(grid), 256):
        chunk = grid[start:start + 256]
        wealth = paths @ chunk.T
        drawdowns = path_drawdown(wealth)
        risks[start:start + len(chunk)] = [
            fractional_es_loss(-column, .1) for column in drawdowns.T
        ]
    names = [ASSETS[j] for j in indices] + ["KRW_cash"]
    alpha_order = sorted(range(len(names)), key=lambda j: names[j])

    def tie_key(j: int) -> tuple[float, float, tuple[float, ...]]:
        return -float(means[j]), float(variances[j]), tuple(grid[j, alpha_order])

    feasible = np.flatnonzero(risks <= budget + 1e-12)
    chosen = min(map(int, feasible), key=tie_key)
    control = min(range(len(grid)), key=tie_key)
    return (
        expand_target(indices, grid[chosen]), expand_target(indices, grid[control]),
        float(risks[chosen]), float(risks[control]), budget,
    )


def prepare_utility(
    bundle: AdaptiveMarketBundle, model: Literal["P15", "P19", "P20"], computed: Mask,
) -> tuple[PreparedSignals, PreparedSignals]:
    n = len(computed)
    weights, control = (np.full((n, len(ASSETS) + 1), np.nan) for _ in range(2))
    ready = np.zeros(n, dtype=np.bool_)
    means = np.full((n, len(ASSETS)), np.nan)
    control_means = np.full_like(means, np.nan)
    forecasts: dict[str, Array] = {"scenario_mean": means}
    controls: dict[str, Array] = {"scenario_mean": control_means}
    if model == "P20":
        forecasts.update(path_tail=np.full(n, np.nan), path_budget=np.full(n, np.nan))
        controls.update(path_tail=np.full(n, np.nan), path_budget=forecasts["path_budget"])
    for t in map(int, np.flatnonzero(computed)):
        match model:
            case "P15":
                indices = allocation_indices(bundle, t, GLOBAL, 630)
                if len(indices) < 3:
                    continue
                history = bundle.learning_krw[t - 629:t + 1, list(indices)]
                scenarios = np.prod(1 + history.reshape(126, 5, len(indices)), axis=1) - 1
                weights[t] = growth_target(indices, scenarios, radius=.05)
                control[t] = growth_target(indices, scenarios)
                means[t, list(indices)] = control_means[t, list(indices)] = scenarios.mean(axis=0)
            case "P19":
                indices = allocation_indices(bundle, t, LEVERAGED, 630, actual=("QLD", "IEF"))
                if ASSETS.index("QQQ") not in indices:
                    continue
                history = bundle.learning_krw[t - 629:t + 1, list(indices)]
                scenarios = np.prod(1 + history.reshape(126, 5, len(indices)), axis=1) - 1
                unlevered = tuple(j for j in indices if ASSETS[j] != "QLD")
                columns = [indices.index(j) for j in unlevered]
                weights[t] = growth_target(indices, scenarios, downside=True)
                control[t] = growth_target(unlevered, scenarios[:, columns], downside=True)
                means[t, list(indices)] = scenarios.mean(axis=0)
                control_means[t, list(unlevered)] = scenarios[:, columns].mean(axis=0)
            case "P20":
                names = ("QQQ", "GLD", "IEF", "BIL")
                indices = allocation_indices(bundle, t, names, 756)
                if not indices or not allocation_indices(bundle, t, ("SPY",), 756):
                    continue
                history = bundle.learning_krw[t - 755:t + 1, list(indices)]
                moments = common_moments(bundle, t, tuple(ASSETS[j] for j in indices))
                q, c, risk, control_risk, budget = drawdown_lattice(
                    indices, history, bundle.learning_krw[t - 755:t + 1, ASSETS.index("SPY")],
                    moments.covariance_daily,
                )
                weights[t], control[t] = q, c
                forecasts["path_tail"][t], controls["path_tail"][t] = risk, control_risk
                forecasts["path_budget"][t] = budget
                scenario_mean = np.mean(np.prod(1 + history.reshape(36, 21, len(indices)), axis=1) - 1, axis=0)
                means[t, list(indices)] = control_means[t, list(indices)] = scenario_mean
            case unreachable:
                assert_never(unreachable)
        ready[t] = True
    return (
        PreparedSignals(model, weights, computed, ready, forecasts),
        PreparedSignals(f"C_{model}", control, computed.copy(), ready.copy(), controls),
    )
