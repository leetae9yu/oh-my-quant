from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_math import AdaptiveNumericalError, common_moments, mean_variance_target
from omq.research.adaptive_prediction import prepare_prediction_signals
from omq.research.adaptive_prediction_carry import carry_indices, carry_mean
from omq.research.adaptive_prediction_downside import fit_downside
from omq.research.adaptive_prediction_garch import fit_gjr
from omq.research.adaptive_prediction_regression import fit_ranking
from omq.research.adaptive_prediction_common import TrainingRows, complete_history, validate_bundle
from omq.research.adaptive_types import ASSETS, GROWTH, CashPayout
from tests.test_adaptive_prediction_fixtures import synthetic_bundle


def test_nonfinite_predictor_is_failure_even_before_first_fit() -> None:
    # Given
    bundle = synthetic_bundle(300)
    features = feature_panel(bundle)
    broken = features.values.copy()
    broken[260, 1, 0] = np.nan
    # When / Then
    with pytest.raises(AdaptiveNumericalError, match="prediction_features"):
        prepare_prediction_signals(bundle, replace(features, values=broken), "P01")


def test_nonfinite_mature_label_is_failure_not_dropped_training_row() -> None:
    # Given
    bundle = synthetic_bundle(300)
    features = feature_panel(bundle)
    broken = features.forward_downside.copy()
    broken[260, 1] = np.inf
    # When / Then
    with pytest.raises(AdaptiveNumericalError, match="prediction_labels"):
        prepare_prediction_signals(bundle, replace(features, forward_downside=broken), "P03")


def test_har_slope_penalty_matches_sum_loss_ridge_closed_form() -> None:
    # Given: standardized x already has mean0, variance1.
    x = np.array([[-1.0], [1.0]])
    target_log = np.array([-8.0, -6.0])
    downside = np.exp(target_log) - 1e-8
    # When
    model = fit_downside(x, downside)
    # Then: X'y=2, X'X=2 and penalty=.1.
    assert model.coefficients[0] == pytest.approx(2 / 2.1)
    assert model.intercept == pytest.approx(-7)


def test_pair_orientation_cannot_change_fitted_ranking() -> None:
    # Given
    rows = TrainingRows(
        np.array([0, 0, 0, 1, 1]), np.array([0, 1, 2, 0, 1]),
        np.array([[-1.0], [0.3], [1.0], [-0.8], [0.4]]),
        np.array([-0.1, 0.2, 0.0, -0.2, 0.1]), np.array([1/6, 1/6, 1/6, 1/4, 1/4]),
    )
    reverse = np.arange(4, -1, -1)
    flipped = TrainingRows(
        rows.origins[reverse], rows.assets[reverse], rows.values[reverse],
        rows.labels[reverse], rows.weights[reverse],
    )
    # When
    original, reordered = fit_ranking(rows), fit_ranking(flipped)
    # Then
    np.testing.assert_allclose(original.beta, reordered.beta, atol=1e-10)
    np.testing.assert_allclose(original.mean_utility, reordered.mean_utility)


def test_historical_downside_control_uses_identical_risk_optimizer() -> None:
    # Given
    bundle = synthetic_bundle(640)
    # When
    treatment, control = prepare_prediction_signals(bundle, feature_panel(bundle), "P03")
    # Then
    t = int(np.flatnonzero(control.ready)[0])
    moments = common_moments(bundle, t, GROWTH)
    selected = list(moments.indices)
    d = np.mean(np.minimum(bundle.learning_krw[t - 251:t + 1, selected], 0) ** 2, axis=0)
    std = np.sqrt(np.diag(moments.covariance_daily))
    correlation = moments.covariance_daily / np.outer(std, std)
    covariance = correlation * 42 * np.sqrt(np.outer(d, d))
    expected = mean_variance_target(moments.indices, moments.mean21, covariance)
    # Independent arithmetic ordering perturbs bound weights at machine
    # epsilon; compare much more tightly than the solver's1e-8 feasibility.
    np.testing.assert_allclose(control.weights[t], expected, atol=1e-12)
    np.testing.assert_allclose(control.forecasts["downside_mean"][t, selected], d)
    np.testing.assert_array_equal(treatment.ready, control.ready)


def test_paid_cash_eligibility_requires_actual_full_year_and_forecasts_fx_once() -> None:
    # Given
    bundle = synthetic_bundle(400)
    t = 398
    cash = CashPayout("BIL", bundle.native.closes[300], bundle.native.closes[350], 12.0, "CG")
    bundle = replace(bundle, payouts=(cash,))
    # When
    indices = carry_indices(bundle, t)
    mean = carry_mean(bundle, t, indices)
    # Then
    assert indices == (ASSETS.index("BIL"),)
    assert carry_indices(bundle, 251) == ()
    fx = 0.0001 * np.sin(np.arange(t - 251, t + 1) / 9)
    expected = (1 + 21 / 252 * 0.85 * 0.12) * (1 + 21 * fx.mean()) - 1
    assert mean[0] == pytest.approx(expected)


def test_p05_control_uses_historical_mean_on_identical_actual_assets() -> None:
    # Given
    bundle = synthetic_bundle(300)
    # When
    treatment, control = prepare_prediction_signals(bundle, feature_panel(bundle), "P05")
    # Then
    t = int(np.flatnonzero(control.ready)[0])
    moments = common_moments(bundle, t, ("BIL",))
    np.testing.assert_allclose(
        control.weights[t], mean_variance_target(moments.indices, moments.mean21, 21 * moments.covariance_daily),
    )
    np.testing.assert_array_equal(treatment.ready, control.ready)


def test_gjr_daily_update_scores_next_day_not_entry_skipped_holding_day() -> None:
    # Given
    bundle = synthetic_bundle(545)
    treatment, _ = prepare_prediction_signals(bundle, feature_panel(bundle), "P06")
    t = int(np.flatnonzero(treatment.ready)[0])
    asset = ASSETS.index("QQQ")
    parameters, at_activation = fit_gjr(bundle.learning_krw[:t, asset])
    first = parameters.update(at_activation, float(bundle.learning_krw[t, asset]))
    shock = bundle.learning_krw[t + 1, asset]
    # When
    actual = treatment.forecasts["variance1"][t + 1, asset]
    # Then
    expected = parameters.omega + parameters.alpha * shock**2 + parameters.gamma * (shock < 0) * shock**2 + parameters.beta * first
    assert treatment.forecasts["variance1"][t, asset] == pytest.approx(first)
    assert actual == pytest.approx(expected)
    assert treatment.forecasts["variance21"][t + 1, asset] == pytest.approx(parameters.holding_variance(expected))


def test_failed_gjr_optimizer_is_typed_failure_without_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: intercept only the actual optimizer; retain input validation.
    calls: list[int] = []

    def failed_optimizer(*args: float, **kwargs: float) -> OptimizeResult:
        calls.append(1)
        return OptimizeResult(success=False, message="synthetic nonconvergence", x=np.zeros(4))

    monkeypatch.setattr("omq.research.adaptive_prediction_garch.minimize", failed_optimizer)
    returns = np.random.default_rng(50).normal(0, 0.01, 504)
    # When / Then
    with pytest.raises(AdaptiveNumericalError, match="synthetic nonconvergence"):
        fit_gjr(returns)
    assert len(calls) == 1


def test_declared_core_proxy_bridge_preserves_registered_learning_history() -> None:
    # Given: actual listing starts at275, but an observed declared core proxy
    # supplies learning returns before and on that first actual price date.
    bundle = synthetic_bundle(300)
    asset = ASSETS.index("QQQ")
    actual = bundle.actual_mask.copy()
    proxy = bundle.proxy_learning.copy()
    actual[:275, asset] = False
    proxy[:276, asset] = True
    bridged = replace(bundle, actual_mask=actual, proxy_learning=proxy)
    # When
    validate_bundle(bridged, feature_panel(bridged))
    complete = complete_history(bridged.learning_krw, 252)
    # Then
    assert complete[275, asset]
    assert bridged.learning_krw[275, asset] == bundle.learning_krw[275, asset]
    assert bridged.proxy_learning[275, asset]
