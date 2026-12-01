import numpy as np
import pytest
from scipy.stats import norm

from omq.research.risk_dgp import expected_fz_normal, simulate_risk_path
from omq.research.risk_scores import TailForecast, fz_score, normal_tail


def test_expected_score_identifies_scale_and_es_misspecification() -> None:
    # Given: an exact known normal conditional distribution.
    alpha, sigma = 0.05, 0.01
    correct = normal_tail(0, sigma**2, alpha)
    wrong = (
        normal_tail(0, (sigma * 0.5)**2, alpha),
        normal_tail(0, (sigma * 2)**2, alpha),
        TailForecast(correct.q, correct.e * 1.5),
    )
    # When
    correct_score = expected_fz_normal(correct, sigma, alpha)
    wrong_scores = [expected_fz_normal(tail, sigma, alpha) for tail in wrong]
    # Then: matching VaR alone cannot hide a wrong ES.
    assert all(score > correct_score for score in wrong_scores)


def test_numeric_scores_agree_with_independent_normal_integration() -> None:
    # Given: deterministic midpoint quadrature, not a timing/random-seed assertion.
    sigma, alpha = 0.01, 0.05
    observations = sigma * norm.ppf((np.arange(20_000) + 0.5) / 20_000)
    forecast = normal_tail(0, sigma**2, alpha)
    # When
    numerical = np.mean([fz_score(float(y), forecast.q, forecast.e, alpha) for y in observations])
    # Then
    assert numerical == pytest.approx(expected_fz_normal(forecast, sigma, alpha), abs=1e-6)


def test_garch_truth_only_uses_previous_innovation() -> None:
    # Given
    path = simulate_risk_path("garch", 42)
    # When
    expected_next = 0.000002 + 0.05 * path.returns[:-1] ** 2 + 0.93 * path.conditional_variance[:-1]
    # Then
    np.testing.assert_allclose(path.conditional_variance[1:], expected_next, rtol=0, atol=0)


def test_variance_break_has_exact_fixed_stress_duration() -> None:
    # Given
    path = simulate_risk_path("variance_break", 42)
    # When
    stressed = path.conditional_variance[path.warmup:] == 0.0009
    # Then
    assert np.count_nonzero(stressed) == 420
    assert np.flatnonzero(stressed)[0] == 420
    assert np.flatnonzero(stressed)[-1] == 839
