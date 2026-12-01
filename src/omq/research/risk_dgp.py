"""Known-distribution controls for evaluating risk metrics, not trading models."""

from dataclasses import dataclass
from math import exp, sqrt
from typing import Literal, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from omq.research.risk_scores import TailForecast

Case = Literal["gaussian", "student5", "garch", "variance_break"]
Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SyntheticRiskPath:
    case: Case
    returns: Array
    conditional_variance: Array
    warmup: int


def simulate_risk_path(case: Case, seed: int, evaluation_sessions: int = 1260) -> SyntheticRiskPath:
    """Generate the fixed four DGPs with a known one-step conditional variance."""
    warmup = 252
    count = warmup + evaluation_sessions
    rng = np.random.default_rng(seed)
    match case:
        case "student5":
            innovations = rng.standard_t(5, count) * sqrt(3 / 5)
        case "gaussian" | "garch" | "variance_break":
            innovations = rng.standard_normal(count)
        case unreachable:
            assert_never(unreachable)
    variance = np.full(count, 0.0001)
    returns = np.zeros(count)
    for position in range(count):
        if case == "garch" and position:
            variance[position] = 0.000002 + 0.05 * returns[position - 1] ** 2 + 0.93 * variance[position - 1]
        if case == "variance_break" and warmup + 420 <= position < warmup + 840:
            variance[position] = 0.0009
        returns[position] = sqrt(variance[position]) * innovations[position]
    return SyntheticRiskPath(case, returns, variance, warmup)


def expected_fz_normal(tail: TailForecast, sigma: float, alpha: float) -> float:
    """Analytic expected registered score for a zero-mean normal distribution."""
    z = tail.q / sigma
    cdf, density = float(norm.cdf(z)), float(norm.pdf(z))
    shortfall_gap = tail.q * cdf + sigma * density
    pinball_mean = tail.q * (cdf - alpha) + sigma * density
    return pinball_mean + exp(tail.e) * (
        tail.e - tail.q + shortfall_gap / alpha - 1
    )
