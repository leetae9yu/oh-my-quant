"""Frozen four-state regime signals and monthly allocation schedules."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.data.panel import kst_closes
from omq.models.factors import HMM, filter_probabilities, fit_hmm, viterbi
from omq.strategies.hedge_routing import Weights, fundings

Array = NDArray[np.float64]
States = NDArray[np.int64]
Schedule = dict[str, Weights]
Schedules = dict[str, Schedule]

POLICIES: Final[tuple[Weights, ...]] = (
    {"QQQ": 1.0},
    {"QQQ": 0.75, "BIL": 0.25},
    {"GLD": 0.5, "BIL": 0.5},
    {"BIL": 1.0},
)
R3_RATES: Final[Weights] = {"TLT": 0.5, "BIL": 0.5}
TRAIN_END: Final = pd.Timestamp("2000-01-01")
TREND_SESSIONS: Final = 63


@dataclass(frozen=True, slots=True)
class ScheduleRange:
    first: str = "2000-01-01"
    last: str = "2025-12-01"


@dataclass(frozen=True, slots=True)
class FrozenModel:
    hmm: HMM
    scale: Array
    selected_seed: int
    seed_loglik: tuple[float, float]
    state_order: States
    training_weeks: int


def weekly_factors(daily: pd.DataFrame) -> tuple[Array, pd.DatetimeIndex]:
    """Build non-overlapping five-session sums from the first valid factor row."""
    required = {"nasdaq", "market", "bill", "ten", "gold"}
    missing = required.difference(daily.columns)
    if missing:
        raise ValueError(f"Daily regime inputs lack columns: {sorted(missing)}")
    if not daily.index.is_monotonic_increasing or not daily.index.is_unique:
        raise ValueError("Daily regime input dates must be sorted and unique")

    factors = pd.DataFrame(
        {
            "market": daily["market"],
            "growth": daily["nasdaq"] - daily["market"],
            "d3m": daily["bill"].diff(),
            "d10y": daily["ten"].diff(),
            "gold": pd.Series(
                np.log(daily["gold"].to_numpy(dtype=float)), index=daily.index
            ).diff(),
        },
        index=daily.index,
        dtype=float,
    )
    valid = factors.notna().all(axis=1)
    if not valid.any():
        raise ValueError("Daily regime inputs contain no complete factor row")
    factors = factors.loc[valid.idxmax():]
    if not np.isfinite(factors.to_numpy()).all():
        raise ValueError("Daily regime factors contain a gap after their first valid row")

    weeks = len(factors) // 5
    values = factors.iloc[: weeks * 5].to_numpy().reshape(weeks, 5, 5).sum(axis=1)
    ends = pd.DatetimeIndex(factors.index[4: weeks * 5: 5])
    return values, ends


def fit_frozen_model(weekly: Array, week_ends: pd.DatetimeIndex) -> FrozenModel:
    """Fit seeds 0 and 1 before 2000, then order states by raw Nasdaq mean."""
    training = weekly[week_ends < TRAIN_END]
    if len(training) < 4:
        raise ValueError("At least four complete pre-2000 weeks are required")
    scale = training.std(axis=0)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Pre-2000 factor scales must be finite and positive")

    fits = (fit_hmm(training / scale, 4, 0), fit_hmm(training / scale, 4, 1))
    selected_seed = max(range(2), key=lambda seed: fits[seed].loglik)
    fitted = fits[selected_seed]
    means = fitted.means * scale
    covs = fitted.covs * np.outer(scale, scale)
    nasdaq_means = means[:, 0] + means[:, 1]
    order = np.array(
        sorted(range(4), key=lambda state: (-nasdaq_means[state], state)),
        dtype=np.int64,
    )
    hmm = HMM(
        fitted.start[order],
        fitted.transition[np.ix_(order, order)],
        means[order],
        covs[order],
        fitted.loglik,
    )
    return FrozenModel(
        hmm=hmm,
        scale=scale,
        selected_seed=selected_seed,
        seed_loglik=(fits[0].loglik, fits[1].loglik),
        state_order=order,
        training_weeks=len(training),
    )


def policy_mixture(probabilities: Array) -> Weights:
    """Probability-weight the four common regime policies."""
    if probabilities.shape != (4,) or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("Policy probabilities must be a four-state distribution")
    weights: Weights = {}
    for state, policy in enumerate(POLICIES):
        probability = float(probabilities[state])
        for ticker, weight in policy.items():
            weights[ticker] = weights.get(ticker, 0.0) + probability * weight
    return {ticker: weight for ticker, weight in weights.items() if weight > 0}


def stationary_probabilities(hmm: HMM) -> Array:
    """Return the normalized invariant distribution of the frozen chain."""
    values, vectors = np.linalg.eig(hmm.transition.T)
    stationary = np.real(vectors[:, int(np.argmin(np.abs(values - 1)))])
    if stationary.sum() < 0:
        stationary = -stationary
    stationary /= stationary.sum()
    return stationary


def confirmed_states(proposed: States) -> States:
    """Switch only after the same different state is proposed twice in a row."""
    if not len(proposed):
        return proposed.copy()
    confirmed = np.empty_like(proposed)
    confirmed[0] = proposed[0]
    current = int(proposed[0])
    previous = current
    for index in range(1, len(proposed)):
        suggestion = int(proposed[index])
        if suggestion != current and suggestion == previous:
            current = suggestion
        confirmed[index] = current
        previous = suggestion
    return confirmed


def trend_state(returns: Array) -> int:
    """Map the fixed 63-session Nasdaq trend score to R1..R4 indexes."""
    if returns.shape != (TREND_SESSIONS,):
        raise ValueError("Trend state requires exactly 63 Nasdaq log returns")
    total = float(returns.sum())
    deviation = float(returns.std(ddof=1))
    if deviation == 0:
        score = 0.0 if total == 0 else np.copysign(np.inf, total)
    else:
        score = total / (deviation * np.sqrt(TREND_SESSIONS))
    if score >= 1:
        return 0
    if score >= 0:
        return 1
    if score >= -1:
        return 2
    return 3


def candidate_schedules(
    daily: pd.DataFrame, hmm: HMM, period: ScheduleRange | None = None,
) -> Schedules:
    """Build H0-H4, lagged hindsight D0, and STATIC monthly targets."""
    period = ScheduleRange() if period is None else period
    weekly, week_ends = weekly_factors(daily)
    probabilities = filter_probabilities(weekly, hmm)
    hindsight = viterbi(weekly, hmm)
    week_closes = kst_closes(week_ends)
    daily_closes = kst_closes(pd.DatetimeIndex(daily.index))
    evaluation_fundings = fundings(period.first, period.last)
    hindsight_first = str((pd.Period(period.first[:7], "M") - 1).start_time.date())
    hindsight_fundings = fundings(hindsight_first, period.last)

    def week_before(funding: pd.Timestamp) -> int:
        position = int(week_closes.searchsorted(funding, side="left")) - 1
        if position < 0:
            raise ValueError(f"No complete factor week precedes {funding}")
        return position

    proposed = np.array(
        [int(probabilities[week_before(funding)].argmax()) for funding in evaluation_fundings],
        dtype=np.int64,
    )
    confirmed = confirmed_states(proposed)
    static = policy_mixture(stationary_probabilities(hmm))
    schedules: Schedules = {
        name: {} for name in ("H0_hard", "H1_soft", "H2_rates", "H3_confirm",
                              "H4_trend", "D0_hindsight", "STATIC")
    }
    lagged_hindsight = [
        int(hindsight[week_before(funding)]) for funding in hindsight_fundings
    ]
    for index, funding in enumerate(evaluation_fundings):
        month = f"{funding:%Y-%m}"
        week = week_before(funding)
        state = int(proposed[index])
        daily_position = int(daily_closes.searchsorted(funding, side="left")) - 1
        if daily_position < TREND_SESSIONS:
            raise ValueError(f"Insufficient daily history before {funding}")
        rate_change = float(
            daily["ten"].iloc[daily_position] - daily["ten"].iloc[daily_position - 63]
        )
        trend = trend_state(
            daily["nasdaq"].iloc[
                daily_position - TREND_SESSIONS + 1: daily_position + 1
            ].to_numpy(dtype=float)
        )
        schedules["H0_hard"][month] = dict(POLICIES[state])
        schedules["H1_soft"][month] = policy_mixture(probabilities[week])
        schedules["H2_rates"][month] = (
            dict(R3_RATES) if state == 2 and rate_change <= 0 else dict(POLICIES[state])
        )
        schedules["H3_confirm"][month] = dict(POLICIES[int(confirmed[index])])
        schedules["H4_trend"][month] = dict(POLICIES[trend])
        schedules["D0_hindsight"][month] = dict(POLICIES[lagged_hindsight[index]])
        schedules["STATIC"][month] = dict(static)
    return schedules
