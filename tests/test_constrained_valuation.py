import numpy as np
import pandas as pd
import pytest

from omq.research.constrained_valuation import (
    expanding_valuation_forecasts,
    valuation_schedule,
)
from omq.research.valuation_predictability import forward_log_sum


def _inputs(
    months: int = 150,
    start: str = "1980-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    index = pd.period_range(start, periods=months, freq="M")
    monthly_log = pd.Series(
        0.02 * np.sin(np.arange(months, dtype=float) / 4),
        index=index,
    )
    target = forward_log_sum(monthly_log, 12)
    predictors = pd.DataFrame({
        "P1_log_cape": -target,
        "P2_top500_ep": target,
    }).fillna(0.25)
    returns = pd.DataFrame({
        "SPY": np.expm1(monthly_log),
        "BIL": 0.0,
    }, index=index)
    return predictors, returns, target


def _number(frame: pd.DataFrame, row: int, column: str) -> float:
    return float(frame[column].to_numpy(dtype=float)[row])


def test_wrong_sign_sets_zero_beta_and_refits_intercept_to_training_mean() -> None:
    # Given: E/P has the opposite of its preregistered positive relationship.
    predictors, returns, _ = _inputs()
    predictors["P2_top500_ep"] = -predictors["P2_top500_ep"]

    # When: the first eligible expanding forecast is fitted.
    result = expanding_valuation_forecasts(predictors, returns)
    training_counts = result.diagnostics["training_count"].to_numpy(dtype=int)
    row = int(np.flatnonzero(training_counts == 120)[0])

    # Then: its constrained slope is zero and its intercept is the common y mean.
    assert _number(result.diagnostics, row, "P2_top500_ep_beta") < 0
    assert _number(result.diagnostics, row, "P2_top500_ep_constrained_beta") == 0
    assert _number(
        result.diagnostics, row, "P2_top500_ep_constrained_intercept"
    ) == pytest.approx(
        _number(result.forecasts, row, "historical_mean")
    )


def test_each_constrained_prediction_is_floored_before_equal_weighting() -> None:
    # Given: correct-sign fits and a forecast point yielding -1 and +1 individually.
    predictors, returns, _ = _inputs()
    forecast_position = 131
    predictors.iloc[forecast_position] = [1.0, 1.0]

    # When: C1 is produced.
    result = expanding_valuation_forecasts(predictors, returns)
    p1 = (
        _number(result.diagnostics, forecast_position, "P1_log_cape_constrained_intercept")
        + _number(result.diagnostics, forecast_position, "P1_log_cape_constrained_beta")
    )
    p2 = (
        _number(result.diagnostics, forecast_position, "P2_top500_ep_constrained_intercept")
        + _number(result.diagnostics, forecast_position, "P2_top500_ep_constrained_beta")
    )

    # Then: the negative component contributes zero before the two are averaged.
    assert p1 < 0 < p2
    assert _number(
        result.forecasts, forecast_position, "C1_constrained"
    ) == pytest.approx((max(p1, 0) + p2) / 2)


def test_twelve_month_maturity_cutoff_still_forecasts_unknown_recent_targets() -> None:
    # Given: history spanning December 1999 and unknown targets for the final 12 months.
    predictors, returns, _ = _inputs(months=160, start="1988-01")

    # When: expanding forecasts are produced.
    result = expanding_valuation_forecasts(predictors, returns)

    # Then: the parent schema includes a tradable prior-month forecast and keeps recent rows.
    assert result.forecasts.columns.tolist() == [
        "month",
        "target",
        "C0_unrestricted",
        "C1_constrained",
        "historical_mean",
    ]
    assert _number(result.diagnostics, 130, "training_count") == 119
    assert _number(result.diagnostics, 131, "training_count") == 120
    december = int(np.flatnonzero(
        result.forecasts["month"].to_numpy(dtype=str) == "1999-12"
    )[0])
    assert np.isfinite(_number(result.forecasts, december, "C1_constrained"))
    assert np.isnan(_number(result.forecasts, -1, "target"))
    assert np.isfinite(_number(result.forecasts, -1, "C1_constrained"))


def test_common_complete_mask_is_shared_by_both_models_and_predictors() -> None:
    # Given: one E/P value is absent from the otherwise first 120-row training set.
    predictors, returns, _ = _inputs()
    predictors.iloc[10, 1] = np.nan

    # When: forecasts are fitted around the minimum-sample boundary.
    result = expanding_valuation_forecasts(predictors, returns)

    # Then: both C0 and C1 wait for the same 120 complete rows.
    assert _number(result.diagnostics, 131, "training_count") == 119
    assert np.isnan(_number(result.forecasts, 131, "C0_unrestricted"))
    assert np.isnan(_number(result.forecasts, 131, "C1_constrained"))
    assert _number(result.diagnostics, 132, "training_count") == 120
    assert np.isfinite(_number(result.forecasts, 132, "C0_unrestricted"))
    assert np.isfinite(_number(result.forecasts, 132, "C1_constrained"))


def test_schedule_uses_only_past_closes_and_expires_prediction_after_three_months() -> None:
    # Given: December's forecast, 63 prior closes, and an extreme January decision-time return.
    decision = pd.Timestamp("2000-01-03 09:00", tz="Asia/Seoul")
    past = pd.date_range(
        end="1999-12-31 16:00",
        periods=63,
        freq="B",
        tz="America/New_York",
    )
    closes = past.append(pd.DatetimeIndex([decision.tz_convert("America/New_York")]))
    values = np.tile(np.array([-0.01, 0.01]), 32)
    daily = pd.Series(values, index=closes)
    forecasts = pd.Series([0.12], index=pd.PeriodIndex(["1999-12"], freq="M"))
    decisions = pd.Series(
        [decision, decision + pd.DateOffset(months=3)],
        index=["2000-01", "2000-04"],
    )

    # When: the decision-close return is changed after computing the schedule.
    original = valuation_schedule(forecasts, daily, decisions)
    changed = daily.copy()
    changed.iloc[-1] = 10.0
    after = valuation_schedule(forecasts, changed, decisions)

    # Then: January uses December unchanged, while April exceeds the carry window.
    assert original["2000-01"] == after["2000-01"]
    assert 0 < original["2000-01"]["SPY"] <= 1
    assert original["2000-04"] == {"SPY": 0.0, "BIL": 1.0}
