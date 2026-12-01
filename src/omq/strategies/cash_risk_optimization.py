"""Long-only native-cash optimizers; no execution-state or future prices."""

from dataclasses import dataclass
from typing import override

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog, minimize

from omq.research.risk_program_scenarios import empirical_es_loss

Array = NDArray[np.float64]


@dataclass(frozen=True)
class CashPolicyInfeasible(Exception):
    policy: str
    month: str
    constraint: str

    @override
    def __str__(self) -> str:
        return f"{self.policy} {self.month}: {self.constraint}"


def desired_cash_target(mean: Array, covariance: Array, cap: float) -> Array:
    """Common D target: maximize the frozen mean, subject to KRW volatility."""
    start = np.zeros(len(mean))
    start[4] = 1  # Native KRW is exactly riskless in the KRW numeraire.
    solved = minimize(
        lambda w: float(-mean @ w), start, jac=lambda w: -mean,
        bounds=[(0, 1)] * len(mean), method="SLSQP",
        constraints=(
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(len(w))},
            {"type": "ineq", "fun": lambda w: cap**2 - w @ covariance @ w,
             "jac": lambda w: -2 * covariance @ w},
        ), options={"maxiter": 500, "ftol": 1e-11},
    )
    weights = np.asarray(solved.x, dtype=float)
    if not solved.success or weights @ covariance @ weights > cap**2 + 1e-7:
        raise CashPolicyInfeasible("D_desired", "", str(solved.message))
    return weights


def cash_es_target(mean: Array, scenarios: Array, cap: float) -> Array:
    """C3 has five assets including KRW, common mean/cap, and no fitted penalty."""
    rows, assets = scenarios.shape
    objective = np.r_[-mean, 0.0, np.zeros(rows)]
    scenario_rows = np.c_[-scenarios, -np.ones(rows), -np.eye(rows)]
    es_row = np.r_[np.zeros(assets), 1, np.full(rows, 1 / (0.05 * rows))]
    solved = linprog(
        objective, A_ub=np.vstack((scenario_rows, es_row)),
        b_ub=np.r_[np.zeros(rows), cap],
        A_eq=np.r_[np.ones(assets), np.zeros(1 + rows)][None, :], b_eq=[1.0],
        bounds=[(0, 1)] * assets + [(None, None)] + [(0, None)] * rows,
        method="highs",
    )
    if not solved.success:
        raise CashPolicyInfeasible("C3", "", str(solved.message))
    weights = np.asarray(solved.x[:assets], dtype=float)
    if empirical_es_loss(scenarios @ weights) > cap + 1e-7:
        raise CashPolicyInfeasible("C3", "", "ES constraint violated")
    return np.r_[weights, 0.0]  # D's shared vector also has a USD cash coordinate.
