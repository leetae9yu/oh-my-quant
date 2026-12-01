from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import t as student_t

from omq.research.adaptive_prediction_carry import paid_cash_yield
from omq.research.adaptive_prediction_common import Standardizer, TrainingRows, top_three
from omq.research.adaptive_prediction_downside import fit_downside
from omq.research.adaptive_prediction_garch import GJRParameters, fit_gjr, gjr_likelihood, variance_path
from omq.research.adaptive_prediction_quantiles import empirical_quantiles, fit_quantiles, quantile_moments
from omq.research.adaptive_prediction_regression import fit_ranking, fit_residual, pair_loss, pair_sample
from omq.research.adaptive_types import ASSETS, CashPayout
from tests.test_adaptive_prediction_fixtures import synthetic_bundle


def test_residual_ridge_uses_mean_loss_and_shared_deviation_penalties() -> None:
    # Given: centered unit feature, y=x, one observed asset.
    rows = TrainingRows(
        np.array([0, 1]), np.array([1, 1]), np.array([[-1.0], [1.0]]),
        np.array([-1.0, 1.0]), np.array([0.5, 0.5]),
    )
    # When
    model = fit_residual(rows)
    # Then: b=10d and1-b-d=d give b=10/12,d=1/12.
    assert model.shared[0] == pytest.approx(10 / 12)
    assert model.deviations[1, 0] == pytest.approx(1 / 12)
    np.testing.assert_array_equal(model.deviations[2], 0)
    assert model.predict(np.array([[1.0], [1.0]]), (1, 2)) == pytest.approx([11 / 12, 10 / 12])


def test_residual_intercept_uses_normalized_origin_mass() -> None:
    # Given
    rows = TrainingRows(
        np.array([0, 1]), np.array([1, 1]), np.zeros((2, 1)),
        np.array([1.0, 3.0]), np.array([0.25, 0.75]),
    )
    # When
    fitted = fit_residual(rows)
    # Then: weighted mean2.5 divided by1+intercept penalty1.
    assert fitted.intercepts[1] == pytest.approx(1.25)


def test_transform_uses_unweighted_population_scale_and_clipping() -> None:
    # Given
    values = np.array([[0.0, 7.0], [2.0, 7.0], [10.0, 7.0]])
    # When
    transform = Standardizer.fit(values)
    # Then
    np.testing.assert_allclose(transform.mean, [4, 7])
    np.testing.assert_allclose(transform.scale, [np.sqrt(56 / 3), 0])
    np.testing.assert_allclose(transform.apply(np.array([[100.0, 50.0]])), [[5, 0]])


def test_quantile_crossing_is_sorted_before_fixed_quadrature() -> None:
    # Given
    raw = np.array([[0.3, -0.2, 0.1, -0.1, 0.0]])
    # When
    mean, covariance = quantile_moments(raw, np.array([[0.08]]))
    # Then: sorted[-.2,-.1,0,.1,.3].
    assert mean[0] == pytest.approx(0.015)
    assert covariance[0, 0] == pytest.approx(0.04 + 0.5 * (0.15 * 0.04 + 0.225 * 0.01))


def test_empirical_prior_keeps_origin_equal_fractional_mass() -> None:
    # Given: first origin has two rows; the second has one.
    # When
    quantiles = empirical_quantiles(np.array([0.0, 2.0, 10.0]), np.array([0.25, 0.25, 0.5]))
    # Then
    np.testing.assert_array_equal(quantiles, [0, 0, 2, 10, 10])


def test_hgb_uses_real_quantile_models_and_pooled_unseen_asset_prior() -> None:
    # Given
    rows = TrainingRows(
        np.repeat(np.arange(40), 2), np.tile([1, 2], 40),
        np.linspace(-1, 1, 80)[:, None], np.tile([0.0, 0.2], 40), np.full(80, 1 / 80),
    )
    # When
    model = fit_quantiles(rows)
    # Then
    np.testing.assert_allclose(model.unconditional[1], 0)
    np.testing.assert_allclose(model.unconditional[2], 0.2)
    np.testing.assert_allclose(model.unconditional[3], [0, 0, 0, 0.2, 0.2])
    assert all(regressor.n_iter_ == 100 for regressor in model.regressors)
    assert np.isfinite(model.predict(np.array([[0.1]]), (3,))).all()


def test_downside_smearing_recovers_arithmetic_not_geometric_moment() -> None:
    # Given: no informative slopes, heterogeneous positive moment labels.
    downside = np.array([0.0001, 0.0004, 0.0009])
    # When
    model = fit_downside(np.ones((3, 4)), downside)
    # Then
    assert model.predict(np.ones((1, 4)))[0] == pytest.approx(downside.mean() + 1e-8)
    assert model.smearing > 1
    np.testing.assert_array_equal(model.coefficients, 0)


def test_pairs_reverse_symmetrically_and_ties_have_half_response() -> None:
    # Given
    rows = TrainingRows(
        np.array([0, 0, 0]), np.array([1, 2, 3]), np.array([[1.0], [2.0], [3.0]]),
        np.array([0.1, 0.1, 0.5]), np.full(3, 1 / 3),
    )
    # When
    sample = pair_sample(rows, rows.values)
    # Then
    np.testing.assert_array_equal(sample.differences[:3], -sample.differences[3:])
    np.testing.assert_array_equal(sample.labels[:3], 1 - sample.labels[3:])
    assert sample.labels[0] == 0.5
    assert sample.weights.sum() == pytest.approx(1)
    assert pair_loss(np.zeros(1), sample)[0] == pytest.approx(np.log(2))


def test_ranking_control_unseen_assets_receive_training_pooled_mean() -> None:
    # Given
    rows = TrainingRows(
        np.array([0, 0, 1, 1, 1]), np.array([0, 1, 0, 1, 2]), np.arange(5.0)[:, None],
        np.array([0.0, 0.2, 0.0, 0.4, 0.8]), np.array([1/4, 1/4, 1/6, 1/6, 1/6]),
    )
    # When
    model = fit_ranking(rows)
    # Then
    assert model.mean_utility[1] == pytest.approx(0.3)
    assert model.mean_utility[3] == pytest.approx(0.25)
    tied = top_three((0, 1, 2, 3), np.zeros(4))
    assert tied[ASSETS.index("SPY")] == 0


def test_paid_cash_includes_capital_gains_and_splits_after_exdate() -> None:
    # Given: two-for-one split after ex, before payment; future payable cash excluded.
    bundle = synthetic_bundle(400)
    closes = bundle.native.closes
    splits = bundle.share_multipliers.copy()
    splits[350, ASSETS.index("BIL")] = 2
    payouts = (
        CashPayout("BIL", closes[300], closes[360], 4.0, "CG"),
        CashPayout("BIL", closes[355], closes[361], 1.0, "ordinary"),
        CashPayout("BIL", closes[390], closes[399], 100.0, "CG"),
    )
    # When
    result = paid_cash_yield(replace(bundle, payouts=payouts, share_multipliers=splits), 398, (3,))
    # Then: (4/2+1)/100, not5/100 and not ex-date credited cash.
    assert result[0] == pytest.approx(0.03)


def test_gjr_path_and_holding_horizon_have_independent_scalar_oracle() -> None:
    # Given
    parameters = GJRParameters(0.00001, 0.03, 0.90, 0.08)
    returns = np.array([-0.02, 0.01, -0.03])
    path = [0.0004]
    for r in returns:
        path.append(0.00001 + 0.03 * r * r + 0.08 * (r < 0) * r * r + 0.9 * path[-1])
    # When
    observed = variance_path(parameters, returns, 0.0004)
    hold = parameters.holding_variance(path[-1])
    # Then: k1 is v2; k21 is v22.
    np.testing.assert_allclose(observed, path)
    p, v = 0.97, path[-1]
    expected = sum(v * p**h + 0.00001 * (1-p**h)/(1-p) for h in range(1, 22))
    assert hold == pytest.approx(expected)
    assert hold != pytest.approx(sum(v * p**h + 0.00001 * (1-p**h)/(1-p) for h in range(21)))


def test_gjr_t5_likelihood_and_gradient_match_independent_density() -> None:
    # Given
    returns = np.array([-0.3, 0.2, 0.6, -0.5])
    theta = np.array([0.03, 0.03, 0.9, 0.08])
    variance = [1.0]
    for r in returns[:-1]:
        variance.append(0.03 + (0.03 + 0.08 * (r < 0)) * r*r + 0.9 * variance[-1])
    scale = np.sqrt(np.array(variance) * 3 / 5)
    # When
    loss, gradient = gjr_likelihood(theta, returns, False)
    # Then
    expected = -np.sum(student_t.logpdf(returns / scale, df=5) - np.log(scale))
    assert loss == pytest.approx(expected)
    for j in range(4):
        delta = np.eye(4)[j] * 1e-6
        numeric = (gjr_likelihood(theta+delta, returns, False)[0] - gjr_likelihood(theta-delta, returns, False)[0]) / 2e-6
        assert gradient[j] == pytest.approx(numeric, abs=1e-6)


def test_symmetric_fit_fixes_gamma_and_constrains_persistence() -> None:
    # Given
    returns = np.random.default_rng(35).standard_t(5, 504) * 0.01
    # When
    parameters, variance1 = fit_gjr(returns, symmetric=True)
    # Then
    assert parameters.gamma == 0
    assert parameters.persistence <= 0.995 + 1e-8
    assert parameters.omega >= 1e-10
    assert variance1 > 0
