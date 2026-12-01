"""Preregistered A1-A3/B1-B3 monthly allocation schedules."""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from omq.research.risk_program_inputs import (
    ASSETS,
    RiskProgramInput,
    RiskProgramInputCache,
    trailing_excess_signals,
)
from .risk_program_controls import (
    B2State,
    advance_b2,
    bootstrap_mean_covariance,
    erc_weights,
    scale_to_volatility,
    weighted_covariance,
)
from .risk_program_diagnostics import PolicyDiagnostic, policy_diagnostic
from .risk_program_distribution import (
    AllocationInfeasible,
    AllocationOutcome,
    AllocationRequest,
    AllocationSuccess,
    bil_target,
    es_allocate,
    variance_allocate,
)

Array = NDArray[np.float64]
POLICIES: Final = (
    "A1_diag",
    "A1_full",
    "A2_static",
    "A2_trend",
    "A3_var",
    "A3_es",
    "B1_plugin",
    "B1_uncertain",
    "B2_fixed",
    "B2_adapt",
    "B3_gauss",
    "B3_empirical",
)


@dataclass(frozen=True, slots=True)
class SchedulePreparationSuccess:
    schedules: dict[str, dict[str, dict[str, float]]]
    diagnostics: tuple[PolicyDiagnostic, ...]


@dataclass(frozen=True, slots=True)
class SchedulePreparationInfeasible:
    schedules: dict[str, dict[str, dict[str, float]]]
    diagnostics: tuple[PolicyDiagnostic, ...]
    failure: AllocationInfeasible


type SchedulePreparationOutcome = (
    SchedulePreparationSuccess | SchedulePreparationInfeasible
)


def _weights_map(weights: Array) -> dict[str, float]:
    return dict(zip(ASSETS, weights.tolist(), strict=True))


def prepare_schedules(cache: RiskProgramInputCache) -> SchedulePreparationOutcome:
    """Prepare all twelve policy schedules with independent previous targets."""
    schedules = {policy: {} for policy in POLICIES}
    previous = {policy: bil_target() for policy in POLICIES}
    diagnostics: list[PolicyDiagnostic] = []
    first = cache.records[0]
    b2_state = B2State(
        0.0,
        0,
        first.label_end_cutoff.isoformat(),
        float(first.mean_usd[0]),
        float(first.cov_usd[0, 0]),
    )
    for record in cache.records:
        cap = record.spy_risk_caps.usd_volatility
        a1_diag = scale_to_volatility(
            record.decision_month,
            "A1_diag",
            erc_weights(record.cov_usd, diagonal=True),
            np.diag(np.diag(record.cov_usd)),
            cap,
        )
        a1_full = scale_to_volatility(
            record.decision_month,
            "A1_full",
            erc_weights(record.cov_usd, diagonal=False),
            record.cov_usd,
            cap,
        )
        if isinstance(a1_full, AllocationInfeasible):
            return SchedulePreparationInfeasible(
                schedules, tuple(diagnostics), a1_full
            )
        outcomes: dict[str, AllocationOutcome] = {
            "A1_diag": a1_diag,
            "A1_full": a1_full,
        }
        for policy, gates in (
            ("A2_static", cache.static_gate_rates),
            ("A2_trend", trailing_excess_signals(record.historical_usd120x4)),
        ):
            weights = a1_full.weights.copy()
            weights[:3] *= gates
            weights[3] = a1_full.weights[3] + float(
                (a1_full.weights[:3] * (1 - gates)).sum()
            )
            outcomes[policy] = AllocationSuccess(
                weights,
                float(np.sqrt(max(0.0, weights @ record.cov_usd @ weights))),
                cap,
                float(record.mean_usd @ weights),
                float(np.abs(weights - previous[policy]).sum()),
                "closed_form_gate",
                "removed sleeve weight retained in BIL",
            )
        common_variance = {
            "A3_var": record.cov_usd,
            "B1_plugin": record.cov_usd,
            "B2_fixed": record.cov_usd,
        }
        for policy, covariance in common_variance.items():
            outcomes[policy] = variance_allocate(AllocationRequest(
                record.decision_month,
                policy,
                record.mean_usd,
                previous[policy],
                cap,
                covariance=covariance,
            ))
        outcomes["A3_es"] = es_allocate(AllocationRequest(
            record.decision_month,
            "A3_es",
            record.mean_usd,
            previous["A3_es"],
            record.spy_risk_caps.usd_es_loss,
            scenarios=record.scenarios_usd_empirical,
        ))
        bootstrap = bootstrap_mean_covariance(
            record.historical_usd120x4, record.decision_month
        )
        outcomes["B1_uncertain"] = variance_allocate(AllocationRequest(
            record.decision_month,
            "B1_uncertain",
            record.mean_usd,
            previous["B1_uncertain"],
            cap,
            covariance=record.cov_usd + bootstrap,
        ))
        next_b2, alarm = advance_b2(b2_state, record)
        active_episode = 12 if alarm else b2_state.episode_remaining
        adaptive_covariance = (
            weighted_covariance(record.historical_usd120x4)
            if active_episode > 0
            else record.cov_usd
        )
        outcomes["B2_adapt"] = variance_allocate(AllocationRequest(
            record.decision_month,
            "B2_adapt",
            record.mean_usd,
            previous["B2_adapt"],
            cap,
            covariance=adaptive_covariance,
        ))
        for policy, scenarios in (
            ("B3_gauss", record.scenarios_usd_gaussian),
            ("B3_empirical", record.scenarios_usd_empirical),
        ):
            outcomes[policy] = es_allocate(AllocationRequest(
                record.decision_month,
                policy,
                record.mean_usd,
                previous[policy],
                record.spy_risk_caps.usd_es_loss,
                scenarios=scenarios,
            ))
        for policy in POLICIES:
            result = outcomes[policy]
            if isinstance(result, AllocationInfeasible):
                return SchedulePreparationInfeasible(
                    schedules, tuple(diagnostics), result
                )
            schedules[policy][record.decision_month] = _weights_map(result.weights)
            diagnostics.append(policy_diagnostic(
                record,
                policy,
                result,
                bootstrap=bootstrap if policy == "B1_uncertain" else None,
                cusum=next_b2.cusum if policy.startswith("B2_") else None,
                alarm=alarm if policy.startswith("B2_") else None,
                episode=active_episode if policy.startswith("B2_") else None,
            ))
            previous[policy] = result.weights
        b2_state = next_b2
    return SchedulePreparationSuccess(schedules, tuple(diagnostics))
