import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import pytest

from omq.research.risk_forecasts import (
    ALPHAS,
    HORIZONS,
    LAMBDA,
    MODELS,
    WINDOW,
    ForecastRequest,
    forecast_target,
)


def _returns(count: int = 550) -> pd.Series:
    days = pd.bdate_range("1998-01-01", periods=count, tz="Asia/Seoul")
    positions = np.arange(count)
    values = 0.0002 + 0.01 * np.sin(positions / 13) + 0.002 * np.cos(positions / 5)
    return pd.Series(values, index=days)


def test_forecast_grid_contains_only_six_frozen_models() -> None:
    # Given
    returns = _returns()

    # When
    result = forecast_target(ForecastRequest(returns, "SPY", "USD"))

    # Then
    assert tuple(result["model"].unique()) == MODELS
    assert tuple(sorted(result["horizon"].unique())) == HORIZONS
    assert tuple(sorted(result["alpha"].unique(), reverse=True)) == ALPHAS
    assert (result["e"] <= result["q"]).all()


def test_mutating_future_returns_cannot_change_issued_forecasts() -> None:
    # Given
    original = _returns()
    cutoff = original.index[525]
    mutated = original.copy()
    mutated.loc[mutated.index > cutoff] += np.linspace(
        0.2, 0.8, int((mutated.index > cutoff).sum())
    )

    # When
    baseline = forecast_target(ForecastRequest(original, "QQQ", "KRW"))
    changed = forecast_target(ForecastRequest(mutated, "QQQ", "KRW"))

    # Then: labels may change, but forecasts already issued may not.
    columns = ["issue", "horizon", "alpha", "model", "mean", "var", "q", "e"]
    pd.testing.assert_frame_equal(
        baseline.loc[baseline["issue"] <= cutoff, columns].reset_index(drop=True),
        changed.loc[changed["issue"] <= cutoff, columns].reset_index(drop=True),
    )


def test_labels_use_exact_future_horizon_endpoint() -> None:
    # Given
    returns = _returns()
    result = forecast_target(ForecastRequest(returns, "GLD", "USD"))
    issue = returns.index[510]

    # When
    one = result.loc[
        (result["issue"] == issue)
        & (result["model"] == "N252")
        & (result["horizon"] == 1)
        & (result["alpha"] == 0.05)
    ].iloc[0]
    twenty_one = result.loc[
        (result["issue"] == issue)
        & (result["model"] == "N252")
        & (result["horizon"] == 21)
        & (result["alpha"] == 0.05)
    ].iloc[0]
    final = result.loc[result["issue"] == returns.index[-1]]

    # Then
    assert one["label_end"] == returns.index[511]
    assert one["y"] == pytest.approx(returns.iloc[511])
    assert twenty_one["label_end"] == returns.index[531]
    assert twenty_one["y"] == pytest.approx(returns.iloc[511:532].sum())
    assert final["label_end"].isna().all()
    assert final["y"].isna().all()


def test_fhs_uses_pre_observation_standardized_residual_history() -> None:
    # Given
    returns = _returns()
    values = returns.to_numpy(dtype=float)
    variance = float(np.var(values[:WINDOW], ddof=1))
    residuals: list[float] = []
    for position in range(WINDOW, 2 * WINDOW):
        prior_mean = float(values[position - WINDOW:position].mean())
        innovation = values[position] - prior_mean
        residuals.append(innovation / np.sqrt(variance))
        variance = LAMBDA * variance + (1 - LAMBDA) * innovation * innovation
    current_mean = float(values[WINDOW:2 * WINDOW].mean())
    scenarios = np.asarray(residuals) * np.sqrt(variance)
    scenarios = scenarios - scenarios.mean() + current_mean

    # When
    result = forecast_target(ForecastRequest(returns, "BIL", "USD"))
    first = result.loc[
        (result["issue"] == returns.index[2 * WINDOW - 1])
        & (result["horizon"] == 1)
        & (result["alpha"] == 0.05)
    ].set_index("model")

    # Then
    assert first.loc["EN94", "var"] == pytest.approx(variance)
    # Forecast atoms each carry probability 1/n, not the sample-estimator correction.
    empirical_variance = float(np.mean((scenarios - scenarios.mean()) ** 2))
    assert first.loc["FHS94", "var"] == pytest.approx(empirical_variance)
    assert first.loc["FHS94", "var"] != pytest.approx(variance)
