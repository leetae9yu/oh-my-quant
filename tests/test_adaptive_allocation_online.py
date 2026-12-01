from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import t as student

from omq.research.adaptive_allocation import AllocationModel, prepare_allocation_signals
from omq.research.adaptive_allocation_online import (
    RunPosterior, covariance_components, initial_posterior, posterior_moments,
    update_run_posterior,
)
from omq.research.adaptive_allocation_geometry import sector_regression
from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_types import ASSETS, GLOBAL
from tests.test_adaptive_allocation import synthetic_bundle


def test_reset_likelihood_uses_prior_and_growth_uses_old_segment() -> None:
    # Given: exactly one populated old segment, away from the forced boundary.
    state = initial_posterior()
    state.probability[:] = 0
    state.probability[20] = 1
    state.mean[20] = 2
    state.kappa[20] = 20.01
    state.alpha[20] = 13
    state.beta[20] = 4
    observation = np.array([-3., -2., -4.])
    hazard = 1 / 126
    prior_likelihood = np.prod(student.pdf(observation, df=6, loc=0, scale=np.sqrt(2 * 1.01 / (3 * .01))))
    old_likelihood = np.prod(student.pdf(observation, df=26, loc=2, scale=np.sqrt(4 * 21.01 / (13 * 20.01))))
    # When
    updated = update_run_posterior(state, observation, hazard)
    # Then
    expected = hazard * prior_likelihood / (hazard * prior_likelihood + (1 - hazard) * old_likelihood)
    assert updated.probability[1] == pytest.approx(expected)
    assert updated.probability[21] == pytest.approx(1 - expected)
    assert updated.probability.sum() == pytest.approx(1)
    np.testing.assert_allclose(updated.mean[1], observation / 1.01)
    np.testing.assert_allclose(updated.mean[21], (20.01 * 2 + observation) / 21.01)


def test_forced_boundary_resets_but_zero_hazard_keeps_all_history() -> None:
    # Given
    bounded = initial_posterior()
    bounded.probability[:] = 0
    bounded.probability[252] = 1
    unlimited = initial_posterior(1)
    # When
    reset = update_run_posterior(bounded, np.ones(3), 1 / 126)
    for _ in range(300):
        unlimited = update_run_posterior(unlimited, np.ones(3), 0)
    # Then
    assert reset.probability[1] == 1
    np.testing.assert_allclose(reset.kappa[1], 1.01)
    np.testing.assert_allclose(unlimited.kappa, 300.01)
    np.testing.assert_allclose(unlimited.mean, 300 / 300.01)


def test_posterior_mixture_keeps_between_state_cross_covariance() -> None:
    # Given: component innovations independent, means co-move across states.
    state = RunPosterior(
        np.array([.25, .75]), np.array([[0., 0., 0.], [2., 3., 4.]]),
        np.full((2, 3), 10.), np.full((2, 3), 3.), np.full((2, 3), 2.),
    )
    scale = np.array([.01, .02, .03])
    # When
    mean, covariance = posterior_moments(state, scale)
    # Then
    expected_between = .25 * .75 * np.outer([2., 3., 4.], [2., 3., 4.]) * np.outer(scale, scale)
    expected_within = np.diag(1.1 * scale ** 2)
    np.testing.assert_allclose(covariance, 21 * (expected_between + expected_within))
    np.testing.assert_allclose(mean, np.clip(21 * .75 * np.array([2., 3., 4.]) * scale, -.2, .2))


@pytest.mark.parametrize("model", ["P07", "P09", "P13", "P16"])
def test_sparse_output_does_not_skip_daily_state_updates(model: AllocationModel) -> None:
    # Given
    bundle = synthetic_bundle(402)
    features = feature_panel(bundle)
    # When
    full = prepare_allocation_signals(bundle, features, model)
    sparse = prepare_allocation_signals(bundle, features, model, positions=np.array([399, 400]))
    # Then
    for daily, subset in zip(full, sparse, strict=True):
        np.testing.assert_array_equal(daily.weights[[399, 400]], subset.weights[[399, 400]])
        for key in daily.forecasts:
            np.testing.assert_array_equal(daily.forecasts[key][[399, 400]], subset.forecasts[key][[399, 400]])
        assert not subset.computed[398]
        assert not subset.ready[398]


def test_covariance_scores_use_yesterdays_forecasts_same_current_vector() -> None:
    # Given: EEM becomes eligible exactly at t=400 and must enter every score.
    bundle = synthetic_bundle(402)
    eem = ASSETS.index("EEM")
    bundle.learning_krw[:23, eem] = np.nan
    bundle.learning_krw[400, eem] = .25
    indices = [ASSETS.index(name) for name in GLOBAL]
    independent = []
    for s in range(275, 401):
        forecasts = covariance_components(bundle.learning_krw[s - 252:s, indices])
        observation = bundle.learning_krw[s, indices]
        independent.append([
            np.linalg.slogdet(cov)[1] + observation @ np.linalg.solve(cov, observation)
            for cov in forecasts
        ])
    score = np.mean(independent, axis=0)
    probability = np.exp(-.5 * (score - score.min()))
    expected = .05 + .85 * probability / probability.sum()
    # When
    signal, control = prepare_allocation_signals(bundle, feature_panel(bundle), "P16", positions=np.array([400]))
    # Then
    np.testing.assert_allclose(signal.forecasts["mean_score"][400], score)
    np.testing.assert_allclose(signal.forecasts["score_weights"][400], expected)
    np.testing.assert_allclose(control.forecasts["score_weights"][400], 1 / 3)
    assert np.isfinite(signal.forecasts["variance21"][400, eem])


def test_changed_current_return_does_not_enter_prior_covariance_forecast() -> None:
    # Given
    bundle = synthetic_bundle(379)
    changed = bundle.learning_krw.copy()
    changed[377] *= 10
    second = replace(bundle, learning_krw=changed)
    indices = [ASSETS.index(name) for name in GLOBAL]
    previous = covariance_components(bundle.learning_krw[125:377, indices])
    r1, r2 = bundle.learning_krw[377, indices], changed[377, indices]
    expected_difference = np.array([r2 @ np.linalg.solve(c, r2) - r1 @ np.linalg.solve(c, r1) for c in previous]) / 126
    # When
    first_signal, _ = prepare_allocation_signals(bundle, feature_panel(bundle), "P16", positions=np.array([377]))
    second_signal, _ = prepare_allocation_signals(second, feature_panel(second), "P16", positions=np.array([377]))
    # Then
    np.testing.assert_allclose(
        second_signal.forecasts["mean_score"][377] - first_signal.forecasts["mean_score"][377],
        expected_difference,
    )


def test_monthly_parameters_activate_after_fit_close_not_on_fit_origin() -> None:
    # Given
    bundle = synthetic_bundle(340)
    features = feature_panel(bundle)
    # When
    signal, control = prepare_allocation_signals(bundle, features, "P07")
    # Then
    assert not signal.ready[261] and signal.ready[262]
    assert not control.ready[261] and control.ready[262]
    for audit in signal.fit_audits:
        position = int(bundle.native.closes.searchsorted(audit.fit_at_kst, side="right"))
        sectors = [ASSETS.index(name) for name in ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")]
        expected_alpha, expected_beta = sector_regression(
            bundle.learning_usd[position - 252:position, ASSETS.index("SPY")],
            bundle.learning_usd[position - 252:position, sectors],
        )
        np.testing.assert_allclose(signal.forecasts["alpha"][position], expected_alpha)
        np.testing.assert_allclose(signal.forecasts["beta"][position], expected_beta)
        if position > 262:
            np.testing.assert_array_equal(
                signal.forecasts["beta"][position - 1], signal.forecasts["beta"][position - 2],
            )
