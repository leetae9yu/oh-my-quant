"""Complete local diagnostics for risk-program allocation decisions."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from omq.research.risk_program_inputs import RiskProgramInput

from .risk_program_distribution import AllocationSuccess

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PolicyDiagnostic:
    decision_month: str
    funding: str
    label_end_cutoff: str
    policy: str
    status: str
    weights: Array
    mean_usd: Array
    covariance_usd: Array
    risk_forecast: float
    risk_cap: float
    objective: float
    target_change: float
    solver: str
    message: str
    bootstrap_mean_covariance: Array | None = None
    cusum: float | None = None
    alarm: bool | None = None
    adaptive_episode_remaining: int | None = None
    gaussian_seed: int | None = None
    scenario_mean_error: float | None = None
    scenario_covariance_error: float | None = None


def policy_diagnostic(
    record: RiskProgramInput,
    policy: str,
    result: AllocationSuccess,
    *,
    bootstrap: Array | None,
    cusum: float | None,
    alarm: bool | None,
    episode: int | None,
) -> PolicyDiagnostic:
    scenarios = (
        record.scenarios_usd_gaussian
        if policy == "B3_gauss"
        else record.scenarios_usd_empirical
    )
    scenario_policy = policy in {"A3_es", "B3_gauss", "B3_empirical"}
    return PolicyDiagnostic(
        record.decision_month,
        record.funding.isoformat(),
        record.label_end_cutoff.isoformat(),
        policy,
        "complete",
        result.weights,
        record.mean_usd,
        record.cov_usd,
        result.risk_forecast,
        result.risk_cap,
        result.objective,
        result.target_change,
        result.solver,
        result.message,
        bootstrap,
        cusum,
        alarm,
        episode,
        record.gaussian_seed if policy == "B3_gauss" else None,
        float(np.max(np.abs(scenarios.mean(axis=0) - record.mean_usd)))
        if scenario_policy
        else None,
        float(
            np.max(
                np.abs(
                    np.cov(scenarios, rowvar=False, ddof=1) - record.cov_usd
                )
            )
        )
        if scenario_policy
        else None,
    )
