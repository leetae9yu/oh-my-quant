import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from omq.data.panel import kst_closes
from omq.models.factors import HMM, filter_probabilities
from omq.strategies import four_regime
from omq.strategies.four_regime import (
    POLICIES,
    ScheduleRange,
    candidate_schedules,
    confirmed_states,
    fit_frozen_model,
    policy_mixture,
    trend_state,
    weekly_factors,
)
from omq.strategies.hedge_routing import fundings

Array = NDArray[np.float64]
States = NDArray[np.int64]


def _hmm() -> HMM:
    return HMM(
        start=np.full(4, 0.25),
        transition=np.full((4, 4), 0.25),
        means=np.zeros((4, 5)),
        covs=np.tile(np.eye(5), (4, 1, 1)),
        loglik=0.0,
    )


def _patch_model_outputs(
    monkeypatch: pytest.MonkeyPatch, probabilities: Array, path: States,
) -> None:
    def frozen_filter(_weekly: Array, _hmm: HMM) -> Array:
        return probabilities

    def retrospective_path(_weekly: Array, _hmm: HMM) -> States:
        return path

    monkeypatch.setattr(four_regime, "filter_probabilities", frozen_filter)
    monkeypatch.setattr(four_regime, "viterbi", retrospective_path)


def _daily(rate_slope: float = 0.0) -> pd.DataFrame:
    days = pd.bdate_range("1999-08-02", "2000-03-31")
    sequence = np.arange(len(days), dtype=float)
    return pd.DataFrame(
        {
            "nasdaq": 0.001 + 0.0001 * np.sin(sequence),
            "market": 0.0005 + 0.0001 * np.cos(sequence),
            "bill": 0.05 + sequence * 1e-6,
            "ten": 0.06 + sequence * rate_slope,
            "gold": np.exp(sequence * 0.0002),
        },
        index=days,
    )


def test_filter_prefix_is_invariant_with_pre2000_frozen_fit() -> None:
    rng = np.random.default_rng(17)
    state_means = np.array([
        [0.009, 0.006, 0.001, 0.002, 0.006],
        [0.003, 0.002, -0.001, 0.001, 0.002],
        [-0.003, -0.002, 0.002, -0.001, -0.002],
        [-0.009, -0.006, -0.002, -0.002, -0.006],
    ])
    states = rng.integers(0, 4, 140)
    weekly = state_means[states] + rng.normal(0, 0.01, (len(states), 5))
    ends = pd.date_range("1998-01-09", periods=len(weekly), freq="7D")

    frozen = fit_frozen_model(weekly, ends)
    full = filter_probabilities(weekly, frozen.hmm)
    prefix = filter_probabilities(weekly[:110], frozen.hmm)

    assert np.allclose(full[:110], prefix)
    assert frozen.training_weeks == int((ends < pd.Timestamp("2000-01-01")).sum())
    nasdaq_means = frozen.hmm.means[:, 0] + frozen.hmm.means[:, 1]
    assert np.all(nasdaq_means[:-1] >= nasdaq_means[1:])


def test_funding_uses_last_completed_five_session_week(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daily = _daily()
    weekly, week_ends = weekly_factors(daily)
    funding = fundings("2000-01-01", "2000-01-01")[0]
    week = int(kst_closes(week_ends).searchsorted(funding, side="left")) - 1
    probabilities = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(weekly), 1))
    probabilities[week] = np.array([0.0, 0.0, 0.0, 1.0])
    probabilities[week + 1] = np.array([1.0, 0.0, 0.0, 0.0])
    _patch_model_outputs(
        monkeypatch, probabilities, np.zeros(len(weekly), dtype=np.int64)
    )

    schedules = candidate_schedules(
        daily, _hmm(), ScheduleRange("2000-01-01", "2000-01-01")
    )

    assert kst_closes(week_ends)[week] < funding
    assert kst_closes(week_ends)[week + 1] > funding
    assert schedules["H0_hard"]["2000-01"] == {"BIL": 1.0}


def test_soft_policy_is_the_probability_weighted_mixture() -> None:
    weights = policy_mixture(np.array([0.1, 0.2, 0.3, 0.4]))

    assert weights == pytest.approx({"QQQ": 0.25, "GLD": 0.15, "BIL": 0.60})


def test_confirmation_starts_at_h0_and_keeps_global_history() -> None:
    proposed = np.array([2, 0, 0, 3, 2, 3, 3], dtype=np.int64)

    confirmed = confirmed_states(proposed)

    assert confirmed.tolist() == [2, 2, 0, 0, 0, 0, 3]


@pytest.mark.parametrize(
    ("rate_slope", "expected"),
    [
        (-0.0001, {"TLT": 0.5, "BIL": 0.5}),
        (0.0, {"TLT": 0.5, "BIL": 0.5}),
        (0.0001, {"GLD": 0.5, "BIL": 0.5}),
    ],
)
def test_rates_policy_uses_nonpositive_63_session_change_only_in_r3(
    monkeypatch: pytest.MonkeyPatch,
    rate_slope: float,
    expected: dict[str, float],
) -> None:
    daily = _daily(rate_slope)
    weekly, _ = weekly_factors(daily)
    probabilities = np.tile(np.array([0.0, 0.0, 1.0, 0.0]), (len(weekly), 1))
    _patch_model_outputs(
        monkeypatch, probabilities, np.zeros(len(weekly), dtype=np.int64)
    )

    schedules = candidate_schedules(
        daily, _hmm(), ScheduleRange("2000-01-01", "2000-01-01")
    )

    assert schedules["H2_rates"]["2000-01"] == expected
    assert schedules["H0_hard"]["2000-01"] == POLICIES[2]


@pytest.mark.parametrize(
    ("score", "expected"),
    [(1.01, 0), (0.01, 1), (-0.99, 2), (-1.01, 3)],
)
def test_trend_score_uses_preregistered_thresholds(
    score: float, expected: int,
) -> None:
    centered = np.linspace(-1, 1, 63)
    centered = (centered - centered.mean()) / centered.std(ddof=1)
    returns: Array = centered + score / float(np.sqrt(63))

    assert trend_state(returns) == expected


def test_trend_score_handles_zero_variance_by_sum_sign() -> None:
    assert trend_state(np.ones(63)) == 0
    assert trend_state(np.zeros(63)) == 1
    assert trend_state(-np.ones(63)) == 3


def test_hindsight_uses_previous_funding_month_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daily = _daily()
    weekly, week_ends = weekly_factors(daily)
    probabilities = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(weekly), 1))
    path = np.zeros(len(weekly), dtype=np.int64)
    hindsight_months = fundings("1999-12-01", "2000-02-01")
    positions = [
        int(kst_closes(week_ends).searchsorted(funding, side="left")) - 1
        for funding in hindsight_months
    ]
    probabilities[positions[1]] = np.array([0.0, 0.0, 0.0, 1.0])
    probabilities[positions[2]] = np.array([0.0, 0.0, 1.0, 0.0])
    path[positions[0]] = 1
    path[positions[1]] = 2
    path[positions[2]] = 3
    _patch_model_outputs(monkeypatch, probabilities, path)

    schedules = candidate_schedules(
        daily, _hmm(), ScheduleRange("2000-01-01", "2000-02-01")
    )

    assert set(schedules) == {
        "H0_hard", "H1_soft", "H2_rates", "H3_confirm",
        "H4_trend", "D0_hindsight", "STATIC",
    }
    assert schedules["D0_hindsight"] == {
        "2000-01": POLICIES[1],
        "2000-02": POLICIES[2],
    }
    assert schedules["H3_confirm"] == {
        "2000-01": POLICIES[3],
        "2000-02": POLICIES[3],
    }
