import numpy as np
import pytest

from omq.models.factors import (
    fit_factor_model, simulate_eras, simulate_factors, simulate_regimes,
    stock_bond_eras, weekly, yield_paths,
)


def _two_regime_sample(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # Given: alternating 40-week calm (1% vol) and stress (4% vol) blocks.
    blocks = []
    for block in range(20):
        vol = 0.01 if block % 2 == 0 else 0.04
        blocks.append(rng.normal(0.0, vol, (200, 6)))
    daily = np.vstack(blocks)
    walk = 0.0005 * rng.standard_normal((len(daily), 2)).cumsum(axis=0)
    yields = np.array([0.03, 0.045]) + walk
    return daily, yields


def test_weekly_drops_the_partial_final_week() -> None:
    daily = np.ones((12, 2))

    assert weekly(daily).tolist() == [[5.0, 5.0], [5.0, 5.0]]


def test_hmm_separates_calm_and_stress_regimes() -> None:
    rng = np.random.default_rng(1)
    daily, yields = _two_regime_sample(rng)

    model = fit_factor_model(daily, yields, states=2, seed=0)

    # Then: regimes are ordered by variance and persist for weeks at a time.
    vols = np.sqrt(np.diag(model.hmm.covs[1]) / np.diag(model.hmm.covs[0]))
    assert vols == pytest.approx(np.full(6, 4.0), rel=0.2)
    assert np.diag(model.hmm.transition).min() > 0.9


def test_bootstrap_draws_only_weeks_of_the_requested_regime() -> None:
    rng = np.random.default_rng(2)
    daily, yields = _two_regime_sample(rng)
    model = fit_factor_model(daily, yields, states=2, seed=0)

    calm = simulate_factors(model, np.zeros(50, dtype=np.int64), rng)
    stress = simulate_factors(model, np.ones(50, dtype=np.int64), rng)

    assert calm.shape == (250, 6)
    assert stress.std() / calm.std() > 3


def test_student_t_draws_match_the_regime_covariance() -> None:
    rng = np.random.default_rng(3)
    daily, yields = _two_regime_sample(rng)
    model = fit_factor_model(daily, yields, states=2, seed=0)

    draws = simulate_factors(model, np.ones(4000, dtype=np.int64), rng, "student_t")

    assert draws.std(axis=0) == pytest.approx(np.full(6, 0.04), rel=0.1)


def test_regime_chain_starts_where_asked() -> None:
    rng = np.random.default_rng(4)
    daily, yields = _two_regime_sample(rng)
    model = fit_factor_model(daily, yields, states=2, seed=0)

    assert simulate_regimes(model, 10, rng, first=1)[0] == 1


def test_yield_paths_revert_toward_theta_and_respect_the_floor() -> None:
    rng = np.random.default_rng(5)
    daily, yields = _two_regime_sample(rng)
    model = fit_factor_model(daily, yields, states=2, seed=0)
    object.__setattr__(model, "kappa", np.array([2.0, 2.0]))
    object.__setattr__(model, "theta", np.array([0.03, 0.04]))

    flat = yield_paths(model, np.zeros((2520, 2)), np.array([0.08, 0.08]))
    crash = yield_paths(model, np.full((10, 2), -0.01), np.array([0.01, 0.01]))

    assert flat[-1] == pytest.approx([0.03, 0.04], abs=1e-4)
    assert crash.min() == 0.0


def test_stock_bond_era_flags_negative_trailing_correlation() -> None:
    rng = np.random.default_rng(6)
    shock = rng.normal(size=(104, 1))
    together = np.hstack([shock, rng.normal(size=(104, 2)), shock, rng.normal(size=(104, 2))])
    opposite = together.copy()
    opposite[:, 3] = -opposite[:, 0]

    eras = stock_bond_eras(np.vstack([together, opposite]))

    assert eras[:51].sum() == 0
    assert eras[103] == 0
    assert eras[-1] == 1


def test_era_bootstrap_uses_matching_era_weeks() -> None:
    rng = np.random.default_rng(7)
    daily, yields = _two_regime_sample(rng)
    model = fit_factor_model(daily, yields, states=2, seed=0)
    object.__setattr__(model, "week_eras", np.r_[np.zeros(400, dtype=np.int64), np.ones(400, dtype=np.int64)])
    blocks = daily.reshape(800, 5, 6)

    draws = simulate_factors(
        model, model.week_labels[400:], rng, eras=np.ones(400, dtype=np.int64),
    ).reshape(400, 5, 6)

    later = {blocks[i].tobytes() for i in range(400, 800)}
    assert all(week.tobytes() in later for week in draws)
    assert simulate_eras(model, 20, rng, first=1)[0] == 1
