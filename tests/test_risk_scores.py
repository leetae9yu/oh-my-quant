import numpy as np
import pytest
from scipy.stats import norm, t

from omq.research.risk_scores import (
    empirical_tail,
    fz_score,
    multivariate_qlike,
    normal_tail,
    qlike,
    t5_tail,
)


def test_known_normal_tail_matches_closed_form() -> None:
    # Given
    alpha = 0.05

    # When
    forecast = normal_tail(0.01, 0.04, alpha)

    # Then
    z = norm.ppf(alpha)
    assert forecast.q == pytest.approx(0.01 + 0.2 * z)
    assert forecast.e == pytest.approx(0.01 - 0.2 * norm.pdf(z) / alpha)


def test_standardized_t5_tail_matches_numerical_tail_mean() -> None:
    # Given
    alpha = 0.01
    scale = np.sqrt(3 / 5)

    # When
    forecast = t5_tail(0.0, 1.0, alpha)

    # Then
    raw_q = t.ppf(alpha, 5)
    numerical = t.expect(lambda x: scale * x, args=(5,), ub=raw_q) / alpha
    assert forecast.q == pytest.approx(scale * raw_q)
    assert forecast.e == pytest.approx(numerical, rel=1e-10)


def test_empirical_es_partially_includes_quantile_atom() -> None:
    # Given: three observations share the median boundary.
    history = np.array([-2.0, 0.0, 0.0, 0.0])

    # When
    forecast = empirical_tail(history, 0.4)

    # Then: the boundary mass is included only as needed, not all averaged.
    assert forecast.q == 0.0
    assert forecast.e == -1.25
    assert forecast.e != pytest.approx(history[history <= forecast.q].mean())


def test_general_fz_score_accepts_positive_expected_shortfall() -> None:
    # Given/When
    score = fz_score(y=0.03, q=0.02, e=0.01, alpha=0.05)

    # Then
    assert np.isfinite(score)


def test_correct_normal_risk_minimizes_expected_registered_scores() -> None:
    # Given: a deterministic quadrature grid from the true standard normal.
    probabilities = np.linspace(0.00005, 0.99995, 20_000)
    observations = norm.ppf(probabilities)
    forecasts = {
        scale: normal_tail(0.0, scale * scale, 0.05)
        for scale in (0.5, 1.0, 2.0)
    }

    # When
    fz_means = {
        scale: np.mean([
            fz_score(float(y), tail.q, tail.e, 0.05)
            for y in observations
        ])
        for scale, tail in forecasts.items()
    }
    qlike_means = {
        scale: np.mean([qlike(float(y), 0.0, scale * scale) for y in observations])
        for scale in forecasts
    }

    # Then
    assert fz_means[1.0] < fz_means[0.5]
    assert fz_means[1.0] < fz_means[2.0]
    assert qlike_means[1.0] < qlike_means[0.5]
    assert qlike_means[1.0] < qlike_means[2.0]


def test_multivariate_moment_score_uses_full_covariance() -> None:
    # Given
    observation = np.array([1.0, -1.0])
    mean = np.zeros(2)
    covariance = np.array([[2.0, 0.5], [0.5, 1.0]])

    # When
    score = multivariate_qlike(observation, mean, covariance)

    # Then
    expected = np.linalg.slogdet(covariance)[1] + (
        observation @ np.linalg.solve(covariance, observation)
    )
    assert score == pytest.approx(expected)
