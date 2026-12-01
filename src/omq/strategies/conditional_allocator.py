"""Preregistered long-only B0/B1 target-weight optimizer."""

from dataclasses import dataclass
from collections.abc import Callable
from typing import Final, Literal, TypedDict, override

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

Array = NDArray[np.float64]
ASSETS: Final = ("QQQ", "GLD", "BIL", "QLD")
QLD_INDEX: Final = ASSETS.index("QLD")
QQQ_INDEX: Final = ASSETS.index("QQQ")
BIL_INDEX: Final = ASSETS.index("BIL")
TURNOVER_PENALTY: Final = 0.001
FEASIBILITY_TOLERANCE: Final = 1e-7


class Constraint(TypedDict):
    type: Literal["eq", "ineq"]
    fun: Callable[[Array], float | Array]


@dataclass(frozen=True, slots=True)
class AllocationError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class AllocationProblem:
    expected_returns: Array
    covariance: Array
    risk_cap: float
    previous_weights: Array
    qld_eligible: bool


@dataclass(frozen=True, slots=True)
class AllocationResult:
    weights: Array
    forecast_risk: float
    risk_cap: float
    objective: float
    target_change: float
    iterations: int
    convergence_message: str

    def as_weights(self) -> dict[str, float]:
        return dict(zip(ASSETS, self.weights.tolist(), strict=True))


def bil_target() -> Array:
    """Return the preregistered first previous target, BIL 100%."""
    weights = np.zeros(len(ASSETS))
    weights[ASSETS.index("BIL")] = 1.0
    return weights


def _validate(problem: AllocationProblem) -> None:
    assets = len(ASSETS)
    if problem.expected_returns.shape != (assets,):
        raise AllocationError("expected returns must follow the four-asset order")
    if problem.covariance.shape != (assets, assets):
        raise AllocationError("covariance must be four by four")
    if problem.previous_weights.shape != (assets,):
        raise AllocationError("previous target must follow the four-asset order")
    values = np.concatenate((
        problem.expected_returns,
        problem.covariance.ravel(),
        problem.previous_weights,
        np.array([problem.risk_cap]),
    ))
    if not np.isfinite(values).all() or problem.risk_cap <= 0:
        raise AllocationError("allocator inputs must be finite with positive risk cap")
    if not np.isclose(problem.previous_weights.sum(), 1.0):
        raise AllocationError("previous target must sum to one")


def optimize(problem: AllocationProblem) -> AllocationResult:
    """Maximize expected return net of target turnover under fixed constraints."""
    _validate(problem)
    assets = len(ASSETS)
    covariance = 0.5 * (problem.covariance + problem.covariance.T)
    qld_upper = 0.5 if problem.qld_eligible else 0.0
    def risk_squared(decision: Array) -> float:
        weights = decision[:assets]
        return float(weights @ covariance @ weights)

    def objective(decision: Array) -> float:
        return float(
            -problem.expected_returns @ decision[:assets]
            + TURNOVER_PENALTY * decision[assets:].sum()
        )

    def objective_jacobian(_decision: Array) -> Array:
        return np.r_[
            -problem.expected_returns,
            np.full(assets, TURNOVER_PENALTY),
        ]

    initial_weights = problem.previous_weights.copy()
    if risk_squared(np.r_[initial_weights, np.zeros(assets)]) > problem.risk_cap**2:
        initial_weights = bil_target()
    initial = np.r_[initial_weights, np.abs(initial_weights - problem.previous_weights)]
    bounds = [(0.0, 1.0)] * assets + [(0.0, None)] * assets
    bounds[QLD_INDEX] = (0.0, qld_upper)
    constraints: tuple[Constraint, ...] = (
        {"type": "eq", "fun": lambda decision: decision[:assets].sum() - 1.0},
        {
            "type": "ineq",
            "fun": lambda decision: (
                1.5 - decision[QQQ_INDEX] - 2 * decision[QLD_INDEX]
            ),
        },
        {
            "type": "ineq",
            "fun": lambda decision: problem.risk_cap**2 - risk_squared(decision),
        },
        {
            "type": "ineq",
            "fun": lambda decision: (
                decision[assets:] - decision[:assets] + problem.previous_weights
            ),
        },
        {
            "type": "ineq",
            "fun": lambda decision: (
                decision[assets:] + decision[:assets] - problem.previous_weights
            ),
        },
    )
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        jac=objective_jacobian,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10, "disp": False},
    )
    weights = np.asarray(result.x[:assets], dtype=float)
    if not problem.qld_eligible:
        weights[BIL_INDEX] += weights[QLD_INDEX]
        weights[QLD_INDEX] = 0.0
    forecast_variance = float(weights @ covariance @ weights)
    violations = (
        abs(float(weights.sum()) - 1.0),
        max(0.0, -float(weights.min())),
        max(0.0, float(weights[QLD_INDEX]) - qld_upper),
        max(0.0, float(weights[QQQ_INDEX] + 2 * weights[QLD_INDEX]) - 1.5),
        max(0.0, forecast_variance - problem.risk_cap**2),
    )
    if not result.success or max(violations) > FEASIBILITY_TOLERANCE:
        raise AllocationError(
            f"SLSQP failed or returned infeasible weights: {result.message}; "
            + f"max_violation={max(violations):.3e}"
        )
    change = float(np.abs(weights - problem.previous_weights).sum())
    return AllocationResult(
        weights=weights,
        forecast_risk=float(np.sqrt(max(0.0, forecast_variance))),
        risk_cap=problem.risk_cap,
        objective=float(problem.expected_returns @ weights - TURNOVER_PENALTY * change),
        target_change=change,
        iterations=int(result.nit),
        convergence_message=str(result.message),
    )
