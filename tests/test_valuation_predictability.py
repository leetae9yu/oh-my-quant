import numpy as np
import pandas as pd
import pytest

from omq.research.valuation_predictability import (
    bootstrap_null_p,
    forward_log_sum,
    forward_max_drawdown,
    holm,
    ols_newey_west,
    oos_r2,
)


def test_forward_log_sum_excludes_current_month() -> None:
    r = pd.Series([10.0, 1.0, 2.0, 3.0])
    assert forward_log_sum(r, 2).tolist()[:2] == [3.0, 5.0]
    assert np.isnan(forward_log_sum(r, 2).tolist()[2])


def test_forward_max_drawdown_measures_path_after_t() -> None:
    r = pd.Series([0.5, 0.1, -0.5, 0.2, 0.0])
    dd = forward_max_drawdown(r, 3).tolist()
    assert dd[0] == pytest.approx(-0.5)
    assert np.isnan(dd[2])


def test_newey_west_recovers_slope_and_widens_with_overlap() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    y = 2.0 * x + rng.normal(size=600)
    fit = ols_newey_west(y, x, 0)
    assert fit.beta == pytest.approx(2.0, abs=0.1)
    overlapped = pd.Series(rng.normal(size=600)).rolling(12).sum().to_numpy()
    base = ols_newey_west(overlapped, x, 0).t_nw
    hac = ols_newey_west(overlapped, x, 11).t_nw
    assert abs(hac) < abs(base) or abs(base) < 1


def test_oos_r2_positive_for_real_signal_and_negative_for_noise() -> None:
    rng = np.random.default_rng(1)
    idx = pd.date_range("1950-01-31", periods=600, freq="ME")
    x = pd.Series(rng.normal(size=600), index=idx)
    y_signal = pd.Series(0.8 * x.to_numpy() + rng.normal(scale=0.5, size=600), index=idx)
    y_noise = pd.Series(rng.normal(size=600), index=idx)
    r2_signal, n = oos_r2(y_signal, x, 1, idx[300])
    r2_noise, _ = oos_r2(y_noise, x, 1, idx[300])
    assert r2_signal > 0.5 and n == 300
    assert r2_noise < 0.05


def test_oos_training_never_uses_unfinished_targets() -> None:
    idx = pd.date_range("1950-01-31", periods=200, freq="ME")
    x = pd.Series(np.arange(200.0), index=idx)
    y = pd.Series(np.where(np.arange(200) < 150, 1.0, 100.0), index=idx)
    r2, n = oos_r2(y, x, 60, idx[150], min_train=50)
    # Training rows whose 60-month target overlaps the regime shift are excluded, so the
    # fit sees only y == 1 and matches the historical mean exactly.
    assert n == 50
    assert r2 == pytest.approx(0.0)


def test_bootstrap_null_is_not_rejected_for_independent_persistent_predictor() -> None:
    rng = np.random.default_rng(2)
    x = np.empty(360)
    x[0] = 0
    for i in range(1, 360):
        x[i] = 0.98 * x[i - 1] + rng.normal()
    r = rng.normal(scale=0.04, size=360)
    target = forward_log_sum(pd.Series(r), 12).to_numpy()
    t = ols_newey_west(target, x, 11).t_nw
    p = bootstrap_null_p(r, x, lambda s: forward_log_sum(s, 12), 11, t, draws=200, seed=3)
    assert p > 0.05


def test_bootstrap_null_rejects_a_real_predictor() -> None:
    rng = np.random.default_rng(4)
    x = np.empty(360)
    x[0] = 0
    for i in range(1, 360):
        x[i] = 0.95 * x[i - 1] + rng.normal()
    r = np.concatenate(([0.0], 0.02 * x[:-1] + rng.normal(scale=0.02, size=359)))
    target = forward_log_sum(pd.Series(r), 12).to_numpy()
    t = ols_newey_west(target, x, 11).t_nw
    p = bootstrap_null_p(r, x, lambda s: forward_log_sum(s, 12), 11, t, draws=200, seed=5)
    assert p < 0.05


def test_holm_adjusts_in_step_down_order() -> None:
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    adjusted = holm(p)
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(0.06)
