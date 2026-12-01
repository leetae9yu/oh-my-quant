from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import pytest

from omq.data.panel import kst_closes
from omq.strategies.variance_scaling import (
    TARGET_EXPOSURE,
    VarianceScalingError,
    calibrate_coefficients,
    exposure,
    nasdaq_proxy_returns,
    prior_us_month_variance,
    weights_for_exposure,
)


def test_prior_us_month_uses_calendar_month_and_kst_cutoff() -> None:
    # Given: the January 31 US close occurs on February 1 KST before funding.
    us_days = pd.DatetimeIndex([
        "1999-12-31",
        "2000-01-28",
        "2000-01-31",
        "2000-02-01",
    ])
    closes = kst_closes(us_days)
    returns = pd.Series([0.90, 0.01, 0.03, 0.80], index=closes)
    funding = pd.Timestamp("2000-02-01 09:00", tz="Asia/Seoul")

    # When
    sample_month, variance, observations, last_close = prior_us_month_variance(
        returns, funding
    )

    # Then: both January observations, including the KST-February close, are used.
    assert sample_month == pd.Period("2000-01", freq="M")
    assert variance == pytest.approx(np.var([0.01, 0.03], ddof=1))
    assert observations == 2
    assert last_close == closes[2]
    assert last_close < funding


def test_training_proxy_preserves_existing_nasdaq_total_returns() -> None:
    # Given: existing learning inputs store Nasdaq total returns as log returns.
    days = pd.DatetimeIndex(["1999-01-04", "1999-01-05"])
    inputs = pd.DataFrame(
        {"nasdaq": np.log1p([0.01, -0.02])},
        index=days,
    )

    # When
    proxy = nasdaq_proxy_returns(inputs)

    # Then
    assert proxy.to_numpy() == pytest.approx([0.01, -0.02])
    assert proxy.index.equals(kst_closes(days))


def test_all_calibrated_exposures_have_clipped_training_mean_point_eight() -> None:
    # Given: heterogeneous training variances that bind both exposure caps.
    variances = [1.0, 4.0, 9.0, 16.0]

    # When
    coefficients = calibrate_coefficients(variances)

    # Then
    for calibration in (
        coefficients.v1_l1,
        coefficients.v1_l15,
        coefficients.v2_l1,
        coefficients.v2_l15,
    ):
        scaled = np.minimum(
            calibration.cap,
            calibration.constant / np.power(variances, calibration.exponent),
        )
        assert scaled.mean() == pytest.approx(TARGET_EXPOSURE, abs=1e-14)
        assert scaled.max() == pytest.approx(calibration.cap)
        assert calibration.mean_error == pytest.approx(0.0, abs=1e-14)


def test_training_coefficients_remain_immutable_during_evaluation() -> None:
    # Given: coefficients calibrated once from fixed training signals.
    coefficients = calibrate_coefficients([1.0, 4.0, 9.0, 16.0])
    original = tuple(
        (item.constant, item.exponent, item.cap, item.achieved_mean)
        for item in (coefficients.v1_l1, coefficients.v1_l15, coefficients.v2_l1, coefficients.v2_l15)
    )

    # When: evaluation variances are mapped without recalibration.
    _ = exposure("V1", 0.01, pd.Period("2000-01", freq="M"), coefficients)
    _ = exposure("V2", 100.0, pd.Period("2025-12", freq="M"), coefficients)

    # Then
    assert tuple(
        (item.constant, item.exponent, item.cap, item.achieved_mean)
        for item in (coefficients.v1_l1, coefficients.v1_l15, coefficients.v2_l1, coefficients.v2_l15)
    ) == original
    with pytest.raises(FrozenInstanceError):
        setattr(coefficients.v2_l15, "constant", 999.0)


def test_unclipped_formulas_react_differently_to_fourfold_variance() -> None:
    # Given: a constant training variance of 4 gives exposure 0.8 for both rules.
    coefficients = calibrate_coefficients([4.0] * 12)
    month = pd.Period("2000-01", freq="M")
    # When: evaluation variance quadruples, away from either exposure cap.
    inverse_vol = exposure("V1", 16.0, month, coefficients)
    inverse_variance = exposure("V2", 16.0, month, coefficients)
    # Then: standard deviation doubles, whereas variance quadruples.
    assert inverse_vol == pytest.approx(0.4)
    assert inverse_variance == pytest.approx(0.2)


def test_listing_cap_and_asset_mapping_are_exact() -> None:
    # Given
    coefficients = calibrate_coefficients([1.0, 4.0, 9.0, 16.0])

    # When: a low variance binds each era's applicable cap.
    before = exposure(
        "V2", 1e-12, pd.Period("2006-06", freq="M"), coefficients
    )
    after = exposure(
        "V2", 1e-12, pd.Period("2006-07", freq="M"), coefficients
    )

    # Then
    assert before == 1.0
    assert weights_for_exposure(before, qld_eligible=False) == {"QQQ": 1.0}
    assert after == 1.5
    assert weights_for_exposure(after, qld_eligible=True) == {
        "QLD": 0.5,
        "QQQ": 0.5,
    }
    assert weights_for_exposure(0.8, qld_eligible=False) == {
        "QQQ": 0.8,
        "BIL": pytest.approx(0.2),
    }
    with pytest.raises(VarianceScalingError):
        _ = weights_for_exposure(1.25, qld_eligible=False)


@pytest.mark.parametrize("variance", [0.0, -1.0, np.nan, np.inf])
def test_invalid_signal_variance_stops_evaluation(variance: float) -> None:
    # Given
    coefficients = calibrate_coefficients([1.0, 4.0, 9.0, 16.0])

    # When / Then
    with pytest.raises(VarianceScalingError):
        _ = exposure(
            "V2", variance, pd.Period("2000-01", freq="M"), coefficients
        )
