"""Cross conditional and uniform moments for the preregistered H1 policies."""

from dataclasses import dataclass
from typing import Final, Literal, assert_never

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
from numpy.typing import NDArray

from omq.research.conditional_inputs import HoldingPanel
from omq.research.conditional_moments import (
    ConditionalMoments,
    HistoryWindow,
    Moments,
    conditional_moments,
    matured_window,
    unconditional_moments,
)
from omq.strategies.conditional_allocator import (
    ASSETS,
    AllocationProblem,
    bil_target,
    optimize,
)

Array = NDArray[np.float64]
Candidate = Literal["M00", "M01", "M10", "M11"]
Schedule = dict[str, dict[str, dict[str, float]]]
CANDIDATES: Final[tuple[Candidate, ...]] = ("M00", "M01", "M10", "M11")
FIRST_MONTH: Final = pd.Period("2000-01", freq="M")
QLD_FIRST_MONTH: Final = pd.Period("2006-07", freq="M")


@dataclass(frozen=True, slots=True)
class CrossedMoments:
    uniform: ConditionalMoments
    conditional: ConditionalMoments

    def select(self, candidate: Candidate) -> Moments:
        """Select the preregistered mean and covariance inputs."""
        match candidate:
            case "M00":
                return self.uniform.mixture
            case "M01":
                return Moments(
                    self.uniform.mixture.mean,
                    self.conditional.mixture.covariance,
                )
            case "M10":
                return Moments(
                    self.conditional.mixture.mean,
                    self.uniform.mixture.covariance,
                )
            case "M11":
                return self.conditional.mixture
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class MomentAblationRun:
    schedules: Schedule
    diagnostics: pd.DataFrame


def decision_probabilities(
    fundings: pd.DatetimeIndex,
    week_closes: pd.DatetimeIndex,
    forward: Array,
) -> pd.DataFrame:
    """Use the last weekly forward probability observed before each funding."""
    values = np.full((len(fundings), forward.shape[1]), np.nan)
    positions = np.asarray(week_closes.searchsorted(fundings, side="left")) - 1
    valid = positions >= 0
    values[valid] = forward[positions[valid]]
    months = pd.PeriodIndex(fundings.tz_localize(None), freq="M")
    return pd.DataFrame(
        values,
        index=months,
        columns=[f"state_{state}" for state in range(forward.shape[1])],
    )


def crossed_moments(
    history: HistoryWindow,
    current_probabilities: Array,
) -> CrossedMoments:
    """Estimate uniform and causal moments through the same shrinkage path."""
    baseline = unconditional_moments(history.returns)
    states = history.probabilities.shape[1]
    uniform_history = HistoryWindow(
        history.returns,
        pd.DataFrame(
            1.0 / states,
            index=history.returns.index,
            columns=history.probabilities.columns,
        ),
    )
    uniform = conditional_moments(
        uniform_history,
        np.full(states, 1.0 / states),
        baseline,
    )
    conditional = conditional_moments(
        history,
        current_probabilities,
        baseline,
    )
    return CrossedMoments(uniform, conditional)


def run_moment_ablation(
    panel: HoldingPanel,
    probabilities: pd.DataFrame,
) -> MomentAblationRun:
    """Build independent M00/M01/M10/M11 target paths and diagnostics."""
    columns = panel.returns.columns.tolist()
    positions = np.array([columns.index(asset) for asset in ASSETS], dtype=np.int64)
    schedules: Schedule = {candidate: {} for candidate in CANDIDATES}
    previous = {candidate: bil_target() for candidate in CANDIDATES}
    rows: list[dict[str, str | float | int | bool]] = []

    for row, funding in enumerate(panel.funding):
        month = panel.returns.index[row]
        if month < FIRST_MONTH:
            continue
        history = matured_window(panel, probabilities, funding)
        crossed = crossed_moments(
            history,
            probabilities.loc[month].to_numpy(dtype=float),
        )
        risk_cap = 0.9 * float(history.returns["SPY"].std(ddof=1))
        eligible = month >= QLD_FIRST_MONTH
        for candidate in CANDIDATES:
            moments = crossed.select(candidate)
            expected = moments.mean[positions]
            covariance = moments.covariance[np.ix_(positions, positions)]
            result = optimize(
                AllocationProblem(
                    expected,
                    covariance,
                    risk_cap,
                    previous[candidate],
                    eligible,
                )
            )
            schedules[candidate][str(month)] = result.as_weights()
            mean_source = "conditional" if candidate in ("M10", "M11") else "uniform"
            covariance_source = (
                "conditional" if candidate in ("M01", "M11") else "uniform"
            )
            diagnostic: dict[str, str | float | int | bool] = {
                "month": str(month),
                "candidate": candidate,
                "mean_source": mean_source,
                "covariance_source": covariance_source,
                "qld_eligible": eligible,
                "risk_forecast": result.forecast_risk,
                "risk_cap": result.risk_cap,
                "objective": result.objective,
                "target_change": result.target_change,
                "iterations": result.iterations,
                "converged": True,
                "convergence_message": result.convergence_message,
            }
            for asset, mean, variance in zip(
                ASSETS,
                expected,
                np.diag(covariance),
                strict=True,
            ):
                diagnostic[f"mean_{asset}"] = float(mean)
                diagnostic[f"variance_{asset}"] = float(variance)
            for state, sample in enumerate(crossed.conditional.effective_samples):
                diagnostic[f"n_eff_state_{state}"] = float(sample)
            rows.append(diagnostic)
            previous[candidate] = result.weights

    return MomentAblationRun(schedules, pd.DataFrame(rows))
