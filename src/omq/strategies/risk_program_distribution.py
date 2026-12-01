"""Shared optimizers and distribution transforms for the risk program."""

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, minimize

from omq.research.risk_program_scenarios import empirical_es_loss

Array = NDArray[np.float64]
ASSET_COUNT: Final = 4
BIL_INDEX: Final = 3
TURNOVER_PENALTY: Final = 0.001
FEASIBILITY_TOLERANCE: Final = 1e-7


@dataclass(frozen=True, slots=True)
class AllocationRequest:
    decision_month: str
    policy: str
    mean: Array
    previous: Array
    risk_cap: float
    covariance: Array | None = None
    scenarios: Array | None = None


@dataclass(frozen=True, slots=True)
class AllocationSuccess:
    weights: Array
    risk_forecast: float
    risk_cap: float
    objective: float
    target_change: float
    solver: str
    message: str


@dataclass(frozen=True, slots=True)
class AllocationInfeasible:
    decision_month: str
    policy: str
    constraint: str
    risk_cap: float
    diagnostic: str


type AllocationOutcome = AllocationSuccess | AllocationInfeasible


def bil_target() -> Array:
    weights = np.zeros(ASSET_COUNT)
    weights[BIL_INDEX] = 1.0
    return weights


def _request_error(request: AllocationRequest) -> str | None:
    if request.mean.shape != (ASSET_COUNT,) or request.previous.shape != (ASSET_COUNT,):
        return "mean and previous weights must follow four-asset order"
    if not np.isfinite(
        np.concatenate((request.mean, request.previous, np.array([request.risk_cap])))
    ).all():
        return "allocation scalars must be finite"
    if request.risk_cap <= 0 or not np.isclose(request.previous.sum(), 1):
        return "risk cap must be positive and previous weights must sum to one"
    return None


def variance_allocate(request: AllocationRequest) -> AllocationOutcome:
    """Maximize common mean net of target-change cost under a variance cap."""
    error = _request_error(request)
    covariance = request.covariance
    if error is not None or covariance is None or covariance.shape != (4, 4):
        return AllocationInfeasible(
            request.decision_month,
            request.policy,
            "input",
            request.risk_cap,
            error or "variance allocator requires a four-by-four covariance",
        )
    covariance = 0.5 * (covariance + covariance.T)
    bil_variance = float(bil_target() @ covariance @ bil_target())
    if bil_variance > request.risk_cap**2 + FEASIBILITY_TOLERANCE:
        return AllocationInfeasible(
            request.decision_month,
            request.policy,
            "variance",
            request.risk_cap,
            f"BIL variance {bil_variance:.12g} exceeds cap squared",
        )

    def objective(decision: Array) -> float:
        return float(
            -request.mean @ decision[:4]
            + TURNOVER_PENALTY * decision[4:].sum()
        )

    def risk_constraint(decision: Array) -> float:
        weights = decision[:4]
        return float(request.risk_cap**2 - weights @ covariance @ weights)

    initial_weights = request.previous
    if float(initial_weights @ covariance @ initial_weights) > request.risk_cap**2:
        initial_weights = bil_target()
    initial = np.r_[initial_weights, np.abs(initial_weights - request.previous)]
    constraints = (
        {"type": "eq", "fun": lambda value: value[:4].sum() - 1},
        {"type": "ineq", "fun": risk_constraint},
        {
            "type": "ineq",
            "fun": lambda value: value[4:] - value[:4] + request.previous,
        },
        {
            "type": "ineq",
            "fun": lambda value: value[4:] + value[:4] - request.previous,
        },
    )
    solved = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 4 + [(0.0, None)] * 4,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-11, "disp": False},
    )
    weights = np.asarray(solved.x[:4], dtype=np.float64)
    variance = float(weights @ covariance @ weights)
    violation = max(
        abs(float(weights.sum()) - 1),
        max(0.0, -float(weights.min())),
        max(0.0, variance - request.risk_cap**2),
    )
    if not solved.success or violation > FEASIBILITY_TOLERANCE:
        return AllocationInfeasible(
            request.decision_month,
            request.policy,
            "variance",
            request.risk_cap,
            f"{solved.message}; max_violation={violation:.3e}",
        )
    change = float(np.abs(weights - request.previous).sum())
    return AllocationSuccess(
        weights,
        float(np.sqrt(max(0.0, variance))),
        request.risk_cap,
        float(request.mean @ weights - TURNOVER_PENALTY * change),
        change,
        "SLSQP",
        str(solved.message),
    )


def es_allocate(request: AllocationRequest) -> AllocationOutcome:
    """Solve the shared long-only expected-shortfall allocation as a linear program."""
    error = _request_error(request)
    scenarios = request.scenarios
    if error is not None or scenarios is None or scenarios.shape[1:] != (4,):
        return AllocationInfeasible(
            request.decision_month,
            request.policy,
            "input",
            request.risk_cap,
            error or "ES allocator requires an Nx4 scenario matrix",
        )
    rows = len(scenarios)
    tail_probability = 0.05
    variables = 9 + rows
    objective = np.zeros(variables)
    objective[:4] = -request.mean
    objective[4:8] = TURNOVER_PENALTY
    inequalities: list[Array] = []
    limits: list[float] = []
    for asset in range(4):
        upper = np.zeros(variables)
        upper[asset], upper[4 + asset] = 1, -1
        inequalities.append(upper)
        limits.append(float(request.previous[asset]))
        lower = np.zeros(variables)
        lower[asset], lower[4 + asset] = -1, -1
        inequalities.append(lower)
        limits.append(float(-request.previous[asset]))
    es_row = np.zeros(variables)
    es_row[8] = 1
    es_row[9:] = 1 / (tail_probability * rows)
    inequalities.append(es_row)
    limits.append(request.risk_cap)
    for row, scenario in enumerate(scenarios):
        loss = np.zeros(variables)
        loss[:4] = -scenario
        loss[8], loss[9 + row] = -1, -1
        inequalities.append(loss)
        limits.append(0)
    equality = np.zeros((1, variables))
    equality[0, :4] = 1
    solved = linprog(
        objective,
        A_ub=np.vstack(inequalities),
        b_ub=np.asarray(limits),
        A_eq=equality,
        b_eq=np.array([1.0]),
        bounds=[(0, 1)] * 4 + [(0, None)] * 4 + [(None, None)] + [(0, None)] * rows,
        method="highs",
    )
    if not solved.success:
        return AllocationInfeasible(
            request.decision_month,
            request.policy,
            "expected_shortfall",
            request.risk_cap,
            str(solved.message),
        )
    weights = np.asarray(solved.x[:4], dtype=np.float64)
    risk = empirical_es_loss(scenarios @ weights)
    violation = max(
        abs(float(weights.sum()) - 1),
        max(0.0, -float(weights.min())),
        max(0.0, risk - request.risk_cap),
    )
    if violation > FEASIBILITY_TOLERANCE:
        return AllocationInfeasible(
            request.decision_month,
            request.policy,
            "expected_shortfall",
            request.risk_cap,
            f"LP returned max_violation={violation:.3e}",
        )
    change = float(np.abs(weights - request.previous).sum())
    return AllocationSuccess(
        weights,
        risk,
        request.risk_cap,
        float(request.mean @ weights - TURNOVER_PENALTY * change),
        change,
        "HiGHS",
        str(solved.message),
    )


def risk_type(request: AllocationRequest) -> Literal["variance", "expected_shortfall"]:
    return "expected_shortfall" if request.scenarios is not None else "variance"
