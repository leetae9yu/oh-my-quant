import numpy as np
import pandas as pd
import pytest
from omq.data.panel import kst_closes
from omq.models.factors import HMM, filter_probabilities, fit_factor_model
from omq.models.scenarios import Segment, compose_labeled
from omq.strategies.regime_routing import (
    BEAR, BULL, CRISIS, monthly_signal, regime_roles, route, route_by_era,
    stationary_bear_share,
)


def _hmm(means: list[list[float]]) -> HMM:
    k = len(means)
    return HMM(
        np.full(k, 1 / k), np.full((k, k), 1 / k), np.array(means),
        np.tile(np.eye(6), (k, 1, 1)), 0.0,
    )


def test_roles_pick_crisis_by_spy_then_bear_by_growth() -> None:
    hmm = _hmm([
        [0.004, 0.001, 0, 0, 0, 0], [0.003, 0.001, 0, 0, 0, 0],
        [-0.002, -0.002, 0, 0, 0, 0], [-0.010, 0.000, 0, 0, 0, 0],
    ])

    assert regime_roles(hmm).tolist() == [BULL, BULL, BEAR, CRISIS]


def test_filter_uses_only_past_weeks() -> None:
    rng = np.random.default_rng(3)
    daily = np.vstack([
        rng.normal(0, 0.01 if b % 2 == 0 else 0.04, (200, 6)) for b in range(10)
    ])
    walk = 0.0005 * rng.standard_normal((len(daily), 2)).cumsum(axis=0)
    model = fit_factor_model(daily, np.array([0.03, 0.045]) + walk, states=2, seed=0)
    weeks = daily.reshape(-1, 5, 6).sum(axis=1)

    full = filter_probabilities(weeks, model.hmm)
    prefix = filter_probabilities(weeks[:100], model.hmm)

    # Then: probabilities up to week 99 ignore every later week.
    assert np.allclose(full[:100], prefix)
    assert np.allclose(full.sum(axis=1), 1.0)


def test_monthly_signal_reads_the_last_complete_week_before_funding() -> None:
    closes = kst_closes(pd.bdate_range("2030-01-01", periods=60))
    bear = np.zeros(12, dtype=bool)
    bear[3] = True

    signal = monthly_signal(closes, bear, "2030-01-01", "2030-02-01")

    # Then: January has no complete week; February (21 closes seen) reads week 3.
    assert signal == {"2030-01": False, "2030-02": True}


def test_route_swaps_targets_on_bear_months() -> None:
    signal = {"2030-01": False, "2030-02": True}
    bear = {m: {"BIL": 1.0} for m in signal}

    assert route(signal, {"QQQ": 1.0}, bear) == {
        "2030-01": {"QQQ": 1.0}, "2030-02": {"BIL": 1.0},
    }


def test_stationary_share_matches_the_chain_long_run_mix() -> None:
    hmm = _hmm([
        [0.004, 0.001, 0, 0, 0, 0], [-0.002, -0.002, 0, 0, 0, 0],
        [-0.010, 0.000, 0, 0, 0, 0],
    ])
    # Given: bull stays 90%, bear and crisis return to bull half the time.
    transition = np.array([[0.9, 0.05, 0.05], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]])
    object.__setattr__(hmm, "transition", transition)

    # Then: stationary distribution is (5/6, 1/12, 1/12), so 1/6 is non-bull.
    assert stationary_bear_share(hmm) == pytest.approx(1 / 6)


def test_route_by_era_picks_the_co_decline_defense() -> None:
    signal = {"2030-01": True, "2030-02": True, "2030-03": False}
    era = {"2030-01": False, "2030-02": True, "2030-03": True}

    schedule = route_by_era(
        signal, era, {"QQQ": 1.0}, {"GLD": 0.5, "BIL": 0.5}, {"BIL": 1.0},
    )

    assert schedule == {
        "2030-01": {"GLD": 0.5, "BIL": 0.5}, "2030-02": {"BIL": 1.0},
        "2030-03": {"QQQ": 1.0},
    }


def test_composer_labels_forced_regimes() -> None:
    rng = np.random.default_rng(4)
    daily = np.vstack([
        rng.normal(0, 0.01 if b % 2 == 0 else 0.04, (200, 6)) for b in range(10)
    ])
    walk = 0.0005 * rng.standard_normal((len(daily), 2)).cumsum(axis=0)
    model = fit_factor_model(daily, np.array([0.03, 0.045]) + walk, states=2, seed=0)
    days = pd.bdate_range("2000-01-03", periods=len(daily))

    factors, labels = compose_labeled(model, days, [Segment(weeks=7, regime=1)], rng)

    assert factors.shape == (35, 6)
    assert labels.tolist() == [1] * 7
    assert labels.dtype == np.int64
