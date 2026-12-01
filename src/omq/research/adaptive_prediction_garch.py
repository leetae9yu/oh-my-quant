"""P06 fixed-start standardized Student-t5 GJR likelihood and forecasts."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_prediction_common import finite
from omq.research.adaptive_types import Array


@dataclass(frozen=True, slots=True)
class GJRParameters:
    omega: float
    alpha: float
    beta: float
    gamma: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta + self.gamma / 2

    def update(self, variance: float, observed_return: float) -> float:
        return (
            self.omega + (self.alpha + self.gamma * (observed_return < 0)) * observed_return ** 2
            + self.beta * variance
        )

    def holding_variance(self, variance1: float) -> float:
        """Exclude entry-day v1: holdings earn increments2 through22."""
        variance = variance1
        total = 0.0
        for _ in range(21):
            variance = self.omega + self.persistence * variance
            total += variance
        return total


def variance_path(parameters: GJRParameters, returns: Array, initial: float) -> Array:
    """v[t] scores r[t]; the final extra element is v[n] for the next day."""
    shocks = (
        parameters.omega + parameters.alpha * returns ** 2
        + parameters.gamma * (returns < 0) * returns ** 2
    )
    recursion = np.r_[initial, shocks]
    return np.asarray(lfilter([1.0], [1.0, -parameters.beta], recursion), dtype=np.float64)


def gjr_likelihood(theta: Array, returns: Array, symmetric: bool) -> tuple[float, Array]:
    """NLL and analytic derivatives in units of the fit's sample variance."""
    omega, alpha, beta = map(float, theta[:3])
    gamma = 0.0 if symmetric else float(theta[3])
    parameters = GJRParameters(omega, alpha, beta, gamma)
    variance = variance_path(parameters, returns, 1.0)[:-1]
    if (variance <= 0).any():
        raise AdaptiveNumericalError("P06_likelihood", "nonpositive conditional variance")
    squares = returns ** 2
    constant = float(gammaln(2.5) - gammaln(3.0) + 0.5 * np.log(3 * np.pi))
    losses = constant + 0.5 * np.log(variance) + 3 * np.log1p(squares / (3 * variance))
    sensitivity = 0.5 / variance - 3 * squares / (variance * (3 * variance + squares))
    drivers = [np.ones(len(returns) - 1), squares[:-1], variance[:-1]]
    if not symmetric:
        drivers.append(squares[:-1] * (returns[:-1] < 0))
    derivative = np.column_stack([
        lfilter([1.0], [1.0, -beta], np.r_[0, driver]) for driver in drivers
    ])
    return float(losses.sum()), derivative.T @ sensitivity


def fit_gjr(returns: Array, symmetric: bool = False) -> tuple[GJRParameters, float]:
    """One SLSQP run only; variance scaling is an exact reparameterization."""
    finite(returns, "P06_fit")
    sample_variance = float(np.var(returns, ddof=1))
    if sample_variance <= 0:
        raise AdaptiveNumericalError("P06_fit", "zero sample variance")
    scaled = returns / np.sqrt(sample_variance)
    initial = np.array([0.07, 0.03, 0.90] if symmetric else [0.03, 0.03, 0.90, 0.08])
    persistence = np.array([0, 1, 1] if symmetric else [0, 1, 1, 0.5])
    result = minimize(
        lambda theta: gjr_likelihood(theta, scaled, symmetric), initial,
        jac=True, method="SLSQP",
        bounds=[(1e-10 / sample_variance, None)] + [(0, None)] * (len(initial) - 1),
        constraints=({
            "type": "ineq", "fun": lambda theta: 0.995 - persistence @ theta,
            "jac": lambda theta: -persistence,
        },),
        options={"maxiter": 250, "ftol": 1e-9},
    )
    if not result.success:
        raise AdaptiveNumericalError("P06_fit", str(result.message))
    theta = finite(np.asarray(result.x), "P06_fit")
    if float(persistence @ theta) > 0.995 + 1e-8 or (theta < 0).any():
        raise AdaptiveNumericalError("P06_fit", "infeasible GJR parameters")
    parameters = GJRParameters(
        float(theta[0] * sample_variance), float(theta[1]), float(theta[2]),
        0.0 if symmetric else float(theta[3]),
    )
    next_variance = float(variance_path(parameters, returns, sample_variance)[-1])
    finite(np.array([next_variance]), "P06_fit")
    return parameters, next_variance
