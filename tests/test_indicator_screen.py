import numpy as np
import pandas as pd
import pytest

from omq.research.indicator_screen import (
    brier,
    causal_forecasts,
    correlation_clusters,
    fit_logistic,
    forward_drawdown_event,
    hysteresis,
    month_end_positions,
    predict_logistic,
)


def test_month_end_positions_pick_last_session() -> None:
    days = pd.DatetimeIndex(["2020-01-30", "2020-01-31", "2020-02-03", "2020-02-28"])
    ends = month_end_positions(days)
    assert ends.tolist() == [1, 3]
    assert ends.index.tolist() == [pd.Period("2020-01", "M"), pd.Period("2020-02", "M")]


def test_forward_drawdown_event_uses_only_later_sessions() -> None:
    log = np.log(np.array([1.0, 0.5, 1.0, 1.1, 0.8, 1.0, 1.0]))
    ends = pd.Series([1, 2], index=pd.period_range("2020-01", periods=2, freq="M"))
    event = forward_drawdown_event(log, ends, sessions=3, threshold=-0.15)
    # From position 2: path 1.0, 1.1, 0.88 -> drawdown -20% from the 1.1 peak.
    assert event.tolist() == [1.0, 1.0]
    event_short = forward_drawdown_event(log, ends, sessions=3, threshold=-0.25)
    assert event_short.tolist() == [0.0, 0.0]


def test_forward_drawdown_event_is_nan_when_incomplete() -> None:
    ends = pd.Series([4], index=pd.period_range("2020-01", periods=1, freq="M"))
    assert np.isnan(forward_drawdown_event(np.zeros(6), ends, sessions=3).iloc[0])


def test_logistic_recovers_direction() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(-(-1 + 2 * x)))).astype(float)
    params = fit_logistic(x, y)
    assert params[1] > 1.5
    assert predict_logistic(params, np.array([2.0]))[0] > predict_logistic(params, np.array([-2.0]))[0]


def test_causal_forecasts_train_only_on_resolved_events() -> None:
    idx = pd.period_range("1980-01", periods=200, freq="M")
    x = pd.Series(np.arange(200.0), index=idx)
    event = pd.Series(np.where(np.arange(200) >= 150, 1.0, 0.0), index=idx)
    event.iloc[:10] = 1.0
    out = causal_forecasts(x, event, idx[150], lag_months=4, min_train=50)
    # At t = 150 the latest training row is 146, which has event 0; the model cannot know
    # that the regime flips at 150, so the running frequency stays at 10 / 147.
    assert out["frequency"].iloc[0] == pytest.approx(10 / 147)
    assert out.index[0] == idx[150]


def test_brier_ignores_missing() -> None:
    p = pd.Series([0.2, np.nan, 0.8])
    y = pd.Series([0.0, 1.0, 1.0])
    assert brier(p, y) == pytest.approx((0.04 + 0.04) / 2)


def test_correlation_clusters_link_transitively() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    frame = pd.DataFrame({"a": a, "b": a + 0.01 * rng.normal(size=500),
                          "c": rng.normal(size=500)})
    groups = sorted(sorted(g) for g in correlation_clusters(frame, 0.7))
    assert groups == [["a", "b"], ["c"]]


def test_hysteresis_holds_state_between_thresholds() -> None:
    prob = pd.Series([0.1, 0.5, 0.3, 0.3, 0.05, 0.3])
    on = pd.Series(0.4, index=prob.index)
    off = pd.Series(0.2, index=prob.index)
    assert hysteresis(prob, on, off).tolist() == [False, True, True, True, False, False]
