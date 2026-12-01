"""Closed-form and stateful controls for the risk-program schedules."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from omq.research.risk_program_inputs import RiskProgramInput
from .risk_program_distribution import (
    AllocationInfeasible,
    AllocationOutcome,
    AllocationSuccess,
    bil_target,
)

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class B2State:
    cusum: float
    episode_remaining: int
    label_end_cutoff: str
    forecast_mean: float
    forecast_variance: float


def _stable_seed(month: str, label: str) -> int:
    return int.from_bytes(
        sha256(f"{label}|{month}".encode()).digest()[:8], "little"
    )


def erc_weights(covariance: Array, *, diagonal: bool) -> Array | None:
    risky_covariance = covariance[:3, :3]
    if diagonal:
        volatility = np.sqrt(np.diag(risky_covariance))
        if not np.isfinite(volatility).all() or (volatility <= 0).any():
            return None
        risky = (1 / volatility) / np.sum(1 / volatility)
    else:
        def objective(weights: Array) -> float:
            contributions = weights * (risky_covariance @ weights)
            return float(np.sum((contributions - contributions.mean()) ** 2))

        solved = minimize(
            objective,
            np.full(3, 1 / 3),
            method="SLSQP",
            bounds=[(1e-8, 1.0)] * 3,
            constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
            options={"maxiter": 500, "ftol": 1e-14, "disp": False},
        )
        if not solved.success:
            return None
        risky = np.asarray(solved.x, dtype=np.float64)
    return np.r_[risky, 0.0]


def scale_to_volatility(
    month: str,
    policy: str,
    risky: Array | None,
    covariance: Array,
    risk_cap: float,
) -> AllocationOutcome:
    if risky is None:
        return AllocationInfeasible(
            month, policy, "equal_risk_contribution", risk_cap, "ERC solver failed"
        )
    bil = bil_target()
    bil_risk = float(np.sqrt(max(0.0, bil @ covariance @ bil)))
    if bil_risk > risk_cap:
        return AllocationInfeasible(
            month,
            policy,
            "volatility",
            risk_cap,
            f"BIL forecast volatility {bil_risk:.12g} exceeds cap",
        )
    lower, upper = 0.0, 1.0
    for _ in range(80):
        scale = (lower + upper) / 2
        candidate = bil + scale * (risky - bil)
        risk = float(np.sqrt(max(0.0, candidate @ covariance @ candidate)))
        if risk <= risk_cap:
            lower = scale
        else:
            upper = scale
    weights = bil + lower * (risky - bil)
    forecast = float(np.sqrt(max(0.0, weights @ covariance @ weights)))
    return AllocationSuccess(
        weights,
        forecast,
        risk_cap,
        0.0,
        float(np.abs(weights - bil).sum()),
        "ERC",
        "scaled excess risky exposure toward BIL",
    )


def bootstrap_mean_covariance(history: Array, month: str) -> Array:
    """Estimate mean-parameter covariance from 64 circular 12-label blocks."""
    generator = np.random.default_rng(_stable_seed(month, "B1-bootstrap"))
    means = np.empty((64, history.shape[1]))
    blocks = int(np.ceil(len(history) / 12))
    offsets = np.arange(12)
    for replicate in range(64):
        starts = generator.integers(0, len(history), size=blocks)
        positions = ((starts[:, None] + offsets) % len(history)).ravel()[: len(history)]
        means[replicate] = history[positions].mean(axis=0)
    return np.asarray(np.cov(means, rowvar=False, ddof=1), dtype=np.float64)


def weighted_covariance(history: Array) -> Array:
    """Return 50:50 diagonal-shrunk covariance with a 12-decision half-life."""
    ages = np.arange(len(history) - 1, -1, -1)
    weights = np.exp(np.log(0.5) * ages / 12)
    total = float(weights.sum())
    mean = weights @ history / total
    centered = history - mean
    denominator = total - float(weights @ weights) / total
    sample = (centered * weights[:, None]).T @ centered / denominator
    return 0.5 * (sample + np.diag(np.diag(sample)))


def advance_b2(state: B2State, record: RiskProgramInput) -> tuple[B2State, bool]:
    """Update the fixed CUSUM only when another holding label has matured."""
    cusum = state.cusum
    alarm = False
    remaining = state.episode_remaining
    cutoff = record.label_end_cutoff.isoformat()
    if cutoff != state.label_end_cutoff:
        residual = float(record.historical_usd120x4[-1, 0] - state.forecast_mean)
        variance = max(state.forecast_variance, 1e-12)
        cusum = max(0.0, cusum + residual * residual / variance - 1.5)
        if cusum > 8:
            cusum, remaining, alarm = 0.0, 12, True
    return (
        B2State(
            cusum,
            max(0, remaining - 1),
            cutoff,
            float(record.mean_usd[0]),
            float(record.cov_usd[0, 0]),
        ),
        alarm,
    )
