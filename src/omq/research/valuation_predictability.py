"""Out-of-sample predictability of long-horizon equity excess returns from valuation.

Conventions: monthly observations at month-end t; a predictor x_t uses only information
public by t (see omq.data.valuation for lags); the target is the log excess return over
months t+1..t+h. Overlapping targets are handled with Newey-West errors (lag h-1) and a
residual-bootstrap null that keeps the predictor's own persistence (Stambaugh bias).
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


def forward_log_sum(monthly_log: pd.Series, horizon: int) -> pd.Series:
    """Sum of log returns over the next `horizon` months (NaN when incomplete)."""
    ahead = monthly_log.shift(-1).rolling(horizon, min_periods=horizon).sum()
    return ahead.shift(-(horizon - 1))


def forward_max_drawdown(monthly_simple: pd.Series, horizon: int) -> pd.Series:
    """Worst peak-to-trough loss of the wealth path over months t+1..t+h (<= 0)."""
    values = monthly_simple.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for t in range(len(values) - horizon):
        path = np.cumprod(1 + values[t + 1:t + 1 + horizon])
        if np.isnan(path).any():
            continue
        peak = np.maximum.accumulate(np.concatenate(([1.0], path)))
        out[t] = float(np.min(np.concatenate(([1.0], path)) / peak - 1))
    return pd.Series(out, index=monthly_simple.index)


@dataclass(frozen=True, slots=True)
class Fit:
    beta: float
    t_nw: float
    r2: float
    n: int


def ols_newey_west(y: np.ndarray, x: np.ndarray, lags: int) -> Fit:
    """y = a + b x; t-stat of b with Bartlett-kernel HAC standard errors."""
    mask = ~(np.isnan(y) | np.isnan(x))
    y, x = y[mask], x[mask]
    n = len(y)
    design = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    scores = design * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(lags, n - 1) + 1):
        weight = 1 - lag / (lags + 1)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    bread = np.linalg.inv(design.T @ design)
    cov = bread @ meat @ bread
    r2 = 1 - resid.var() / y.var()
    return Fit(float(coef[1]), float(coef[1] / np.sqrt(cov[1, 1])), float(r2), n)


def bootstrap_null_p(monthly: np.ndarray, x: np.ndarray, target: Callable[[pd.Series], pd.Series],
                     lags: int, t_obs: float, draws: int, seed: int, block: int = 12) -> float:
    """Two-sided p-value of t_obs under H0: no predictability, x follows a fitted AR(1).

    Monthly returns and AR(1) innovations are resampled jointly (keeping their
    contemporaneous correlation) by stationary block bootstrap, the target is rebuilt
    from the resampled returns, and the same overlapping regression is rerun.
    """
    mask = ~(np.isnan(monthly) | np.isnan(x))
    first, last = np.flatnonzero(mask)[[0, -1]]
    r = monthly[first:last + 1]
    z = x[first:last + 1]
    if np.isnan(r).any() or np.isnan(z).any():
        raise ValueError("bootstrap needs a contiguous sample")
    rho, c = np.polyfit(z[:-1], z[1:], 1)
    innov = z[1:] - (c + rho * z[:-1])
    ret = r[1:]
    rng = np.random.default_rng(seed)
    n = len(innov)
    stats = np.empty(draws)
    for d in range(draws):
        idx = np.empty(n, dtype=int)
        pos = int(rng.integers(n))
        for i in range(n):
            if i and rng.random() < 1 / block:
                pos = int(rng.integers(n))
            idx[i] = pos
            pos = (pos + 1) % n
        zs = np.empty(n + 1)
        zs[0] = z[0]
        for i in range(n):
            zs[i + 1] = c + rho * zs[i] + innov[idx[i]]
        rs = pd.Series(np.concatenate(([np.nan], ret[idx])))
        stats[d] = ols_newey_west(target(rs).to_numpy(), zs, lags).t_nw
    return float((np.abs(stats) >= abs(t_obs)).mean())


def oos_r2(y: pd.Series, x: pd.Series, horizon: int, first_forecast: pd.Timestamp | pd.Period,
           min_train: int = 120) -> tuple[float, int]:
    """Campbell-Thompson out-of-sample R^2 vs the expanding historical mean.

    At forecast month t, fit on pairs whose target window ended by t (s <= t - h), so
    no future return enters the estimate. Returns (R^2_OS, number of forecasts).
    """
    frame = pd.DataFrame({"y": y, "x": x})
    errs_model, errs_mean = [], []
    dates = frame.index
    for i, t in enumerate(dates):
        if t < first_forecast or np.isnan(frame["y"].iloc[i]) or np.isnan(frame["x"].iloc[i]):
            continue
        train = frame.iloc[: max(i - horizon + 1, 0)].dropna()
        if len(train) < min_train:
            continue
        b, a = np.polyfit(train["x"], train["y"], 1)
        errs_model.append(frame["y"].iloc[i] - (a + b * frame["x"].iloc[i]))
        errs_mean.append(frame["y"].iloc[i] - train["y"].mean())
    if not errs_model:
        return float("nan"), 0
    model, mean = np.square(errs_model).sum(), np.square(errs_mean).sum()
    return float(1 - model / mean), len(errs_model)


def holm(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (family-wise error control)."""
    order = p_values.sort_values()
    m = len(order)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * order.to_numpy())
    return pd.Series(np.minimum(adjusted, 1.0), index=order.index).reindex(p_values.index)
