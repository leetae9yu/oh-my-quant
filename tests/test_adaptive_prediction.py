from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_market import load_adaptive_market
from omq.research.adaptive_math import AdaptiveNumericalError, common_moments, mean_variance_target
from omq.research.adaptive_prediction import PredictionModel, prepare_prediction_signals
from omq.research.adaptive_prediction_common import mature_origins, monthly_fits, training_rows, weekly_origins
from omq.research.adaptive_types import ASSETS, GLOBAL, AdaptiveMarketBundle, PreparedSignals
from tests.test_adaptive_prediction_fixtures import synthetic_bundle


@pytest.fixture(scope="module")
def prepared() -> tuple[AdaptiveMarketBundle, dict[PredictionModel, tuple[PreparedSignals, PreparedSignals]]]:
    bundle = synthetic_bundle()
    features = feature_panel(bundle)
    models: tuple[PredictionModel, ...] = ("P01", "P02", "P03", "P04", "P05", "P06")
    return bundle, {model: prepare_prediction_signals(bundle, features, model) for model in models}


@pytest.mark.parametrize("model", ["P01", "P02", "P03", "P04", "P05", "P06"])
def test_all_six_models_and_controls_share_readiness_and_raw_target_contract(
    prepared: tuple[AdaptiveMarketBundle, dict[PredictionModel, tuple[PreparedSignals, PreparedSignals]]],
    model: PredictionModel,
) -> None:
    # Given
    bundle, results = prepared
    # When
    treatment, control = results[model]
    # Then
    assert treatment.name == model
    assert control.name == f"C_{model}"
    np.testing.assert_array_equal(treatment.ready, control.ready)
    for signal in (treatment, control):
        assert signal.computed.all()
        assert signal.ready.any()
        assert np.isnan(signal.weights[~signal.ready]).all()
        assert signal.weights.shape == (len(bundle.native.closes), 24)
        np.testing.assert_allclose(signal.weights[signal.ready].sum(axis=1), 1, atol=1e-8)
        assert (signal.weights[signal.ready] >= 0).all()
        for key, forecast in signal.forecasts.items():
            if key == "fit_failure":
                assert np.isin(forecast, (0, 1)).all()
                assert not forecast[signal.ready].any()
            else:
                assert np.isnan(forecast[~signal.ready]).all()
    assert bundle.native.closes[np.flatnonzero(treatment.ready)[0]].year < 2000
    assert np.isnan(bundle.learning_krw[:, ASSETS.index("HYG")]).all()


@pytest.mark.parametrize("model", ["P01", "P02", "P03", "P04", "P05", "P06"])
def test_future_market_changes_leave_all_earlier_targets_and_forecasts_identical(
    prepared: tuple[AdaptiveMarketBundle, dict[PredictionModel, tuple[PreparedSignals, PreparedSignals]]],
    model: PredictionModel,
) -> None:
    # Given
    bundle, results = prepared
    cut = 829
    usd, krw = bundle.learning_usd.copy(), bundle.learning_krw.copy()
    usd[cut + 1:] *= -1.5
    krw[cut + 1:] *= -1.8
    changed = replace(bundle, learning_usd=usd, learning_krw=krw)
    # When
    perturbed = prepare_prediction_signals(changed, feature_panel(changed), model)
    # Then
    for original, after in zip(results[model], perturbed, strict=True):
        np.testing.assert_array_equal(original.weights[:cut + 1], after.weights[:cut + 1])
        for key in original.forecasts:
            np.testing.assert_array_equal(original.forecasts[key][:cut + 1], after.forecasts[key][:cut + 1])


def test_audits_use_strict_label_maturity_and_annual_refits(
    prepared: tuple[AdaptiveMarketBundle, dict[PredictionModel, tuple[PreparedSignals, PreparedSignals]]],
) -> None:
    # Given
    _, results = prepared
    # When
    signals = [results[model][0] for model in ("P01", "P02", "P03", "P04", "P06")]
    # Then
    for signal in signals:
        dates = sorted({audit.fit_at_kst for audit in signal.fit_audits})
        assert all(date.month == 1 for date in dates[1:])
        for audit in signal.fit_audits:
            assert audit.first_origin_kst < audit.latest_label_kst < audit.fit_at_kst
            assert audit.origins >= (504 if signal.name == "P06" else 104)
            assert audit.rows >= audit.origins
            assert audit.fit_at_kst.hour == 9


def test_maturity_rejects_label_ending_exactly_at_fit_timestamp() -> None:
    # Given
    bundle = synthetic_bundle(350)
    features = feature_panel(bundle)
    origin = int(weekly_origins(bundle.native.closes)[20])
    end = origin + 22
    # When
    exact = mature_origins(bundle, features, bundle.native.closes[end])
    later = mature_origins(bundle, features, bundle.native.closes[end] + pd.Timedelta(nanoseconds=1))
    # Then
    assert origin not in exact
    assert origin in later


def test_training_origin_weights_do_not_overweight_wider_asset_dates() -> None:
    # Given
    bundle = synthetic_bundle(600)
    features = feature_panel(bundle)
    origins = np.arange(300, 404, dtype=np.int64)
    valid = np.zeros((600, 23), dtype=np.bool_)
    valid[origins, 0] = True
    valid[origins[::2], 1:3] = True
    # When
    rows = training_rows(features, valid, origins)
    # Then
    assert rows is not None
    assert rows.weights.sum() == pytest.approx(1)
    for origin in origins:
        assert rows.weights[rows.origins == origin].sum() == pytest.approx(1 / 104)
    assert training_rows(features, valid, origins[:-1]) is None


def test_monthly_fits_activate_after_decision_without_rewriting_holiday_origin() -> None:
    # Given: US Friday holiday; Thursday must be that week's origin.
    dates = pd.DatetimeIndex(["1999-12-30 16:00", "2000-01-03 16:00", "2000-01-04 16:00"])
    closes = dates.tz_localize("America/New_York").tz_convert("Asia/Seoul")
    # When
    schedule = monthly_fits(closes)
    origins = weekly_origins(closes)
    # Then
    assert schedule[1] == pd.Timestamp("2000-01-03 09:00", tz="Asia/Seoul")
    assert 0 not in schedule
    assert 0 in origins


def test_batch_fit_activation_cannot_rewrite_pre_fit_close(
    prepared: tuple[AdaptiveMarketBundle, dict[PredictionModel, tuple[PreparedSignals, PreparedSignals]]],
) -> None:
    # Given
    bundle, results = prepared
    # When / Then
    for model in ("P01", "P02", "P03", "P04", "P06"):
        signal = results[model][0]
        activation = int(np.flatnonzero(signal.ready)[0])
        fit_at = signal.fit_audits[0].fit_at_kst
        assert bundle.native.closes[activation - 1] < fit_at < bundle.native.closes[activation]
        assert not signal.ready[activation - 1]
        assert np.isnan(signal.weights[activation - 1]).all()


def test_p01_primary_control_is_zero_residual_mv_not_equal_weight(
    prepared: tuple[AdaptiveMarketBundle, dict[PredictionModel, tuple[PreparedSignals, PreparedSignals]]],
) -> None:
    # Given
    bundle, results = prepared
    control = results["P01"][1]
    t = int(np.flatnonzero(control.ready)[0])
    moments = common_moments(bundle, t, GLOBAL)
    spy = moments.indices.index(ASSETS.index("SPY"))
    # When
    expected = mean_variance_target(
        moments.indices, np.full(len(moments.indices), moments.mean21[spy]), 21 * moments.covariance_daily,
    )
    # Then
    np.testing.assert_allclose(control.weights[t], expected)
    np.testing.assert_array_equal(control.forecasts["residual_mean"][t, list(moments.indices)], 0)


def test_new_asset_is_transferred_without_waiting_for_its_first_training_label(
    prepared: tuple[AdaptiveMarketBundle, dict[PredictionModel, tuple[PreparedSignals, PreparedSignals]]],
) -> None:
    # Given: IEF has252 observations at851, after the first annual fit.
    _, results = prepared
    ief = ASSETS.index("IEF")
    # When
    quantiles = results["P02"][0].forecasts["quantiles"]
    # Then
    assert np.isnan(quantiles[850, ief]).all()
    assert np.isfinite(quantiles[851, ief]).all()
    assert results["P02"][0].ready[851]


def test_mid_history_missing_observation_is_typed_failure_not_warmup() -> None:
    # Given
    bundle = synthetic_bundle(300)
    bad = bundle.learning_krw.copy()
    bad[275, 1] = np.nan
    broken = replace(bundle, learning_krw=bad)
    # When / Then
    with pytest.raises(AdaptiveNumericalError, match="prediction_history"):
        prepare_prediction_signals(broken, feature_panel(broken), "P01")


def test_actual_market_schema_import_only_without_any_fit() -> None:
    # Given: the schema check never calls preparation or creates a feature panel.
    path = Path("data/processed/adaptive_models")
    # When
    bundle = load_adaptive_market(path)
    # Then
    assert bundle.native.tickers == ASSETS
    assert bundle.learning_krw.shape == (len(bundle.native.closes), 23)
    assert bundle.native.closes[0].year < 2000
    assert len(bundle.payouts) > 0
