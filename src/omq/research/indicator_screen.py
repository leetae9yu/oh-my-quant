"""Month-end indicators, forward drawdown events and causal Brier screening.

A month-end row t uses only daily data dated on or before the last US session of month t.
The event for row t is known only after 63 more sessions, so expanding fits at t train on
rows whose event window ended by t.
"""
import numpy as np
import pandas as pd

EVENT_SESSIONS = 63
EVENT_DRAWDOWN = -0.15


def month_end_positions(days: pd.DatetimeIndex) -> pd.Series:
    """Integer position of the last session of each calendar month, indexed by Period."""
    months = days.to_period("M")
    positions = pd.Series(np.arange(len(days)), index=months)
    return positions.groupby(level=0).max()


def forward_drawdown_event(daily_log: np.ndarray, ends: pd.Series,
                           sessions: int = EVENT_SESSIONS, threshold: float = EVENT_DRAWDOWN) -> pd.Series:
    """1.0 if the wealth path over the next `sessions` days falls `threshold` below its running
    peak (starting at the month-end level), NaN when the window is incomplete."""
    out = np.full(len(ends), np.nan)
    for i, end in enumerate(ends.to_numpy()):
        if end + sessions >= len(daily_log):
            continue
        path = np.concatenate(([0.0], np.cumsum(daily_log[end + 1:end + 1 + sessions])))
        drawdown = np.exp(path - np.maximum.accumulate(path)) - 1
        out[i] = float(drawdown.min() <= threshold)
    return pd.Series(out, index=ends.index)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-4, iters: int = 50) -> np.ndarray:
    """Newton-Raphson logistic regression on standardized x; returns [intercept, slope, mean, sd]."""
    mean, sd = float(x.mean()), float(x.std())
    if sd == 0:
        return np.array([np.log(y.mean() / (1 - y.mean())), 0.0, mean, 1.0])
    z = (x - mean) / sd
    design = np.column_stack([np.ones_like(z), z])
    beta = np.zeros(2)
    for _ in range(iters):
        p = _sigmoid(design @ beta)
        grad = design.T @ (y - p) - ridge * np.r_[0.0, beta[1]]
        hess = (design * (p * (1 - p))[:, None]).T @ design + ridge * np.diag([0.0, 1.0])
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return np.array([beta[0], beta[1], mean, sd])


def predict_logistic(params: np.ndarray, x: np.ndarray) -> np.ndarray:
    return _sigmoid(params[0] + params[1] * (x - params[2]) / params[3])


def causal_forecasts(x: pd.Series, event: pd.Series, first: pd.Period, lag_months: int,
                     min_train: int = 120) -> pd.DataFrame:
    """Expanding one-indicator logistic and running-frequency forecasts for each month >= first.

    At month t the training set is rows s <= t - lag_months with observed x and event; the
    lag must cover the event window (63 sessions ~ 3 months, so lag_months = 4 is safe).
    """
    frame = pd.DataFrame({"x": x, "y": event}).sort_index()
    rows = []
    for i, t in enumerate(frame.index):
        if t < first or np.isnan(frame["x"].iloc[i]):
            continue
        train = frame.iloc[: max(i - lag_months + 1, 0)].dropna()
        if len(train) < min_train or train["y"].nunique() < 2:
            continue
        params = fit_logistic(train["x"].to_numpy(), train["y"].to_numpy())
        rows.append({"month": t, "model": float(predict_logistic(params, np.array([frame["x"].iloc[i]]))[0]),
                     "frequency": float(train["y"].mean()), "event": frame["y"].iloc[i]})
    return pd.DataFrame(rows).set_index("month") if rows else pd.DataFrame(columns=["model", "frequency", "event"])


def brier(p: pd.Series, y: pd.Series) -> float:
    mask = p.notna() & y.notna()
    return float(np.mean(np.square(p[mask] - y[mask]))) if mask.any() else float("nan")


def correlation_clusters(frame: pd.DataFrame, threshold: float) -> list[list[str]]:
    """Single-linkage groups of columns whose |Spearman| >= threshold."""
    corr = frame.corr(method="spearman").abs().to_numpy()
    cols = list(frame.columns)
    parent = {c: c for c in cols}

    def root(c: str) -> str:
        while parent[c] != c:
            c = parent[c]
        return c

    for i, a in enumerate(cols):
        for j in range(i + 1, len(cols)):
            if corr[i, j] >= threshold:
                parent[root(cols[j])] = root(a)
    groups: dict[str, list[str]] = {}
    for c in cols:
        groups.setdefault(root(c), []).append(c)
    return list(groups.values())


def hysteresis(prob: pd.Series, on: pd.Series, off: pd.Series) -> pd.Series:
    """Bear flag that switches on above `on`, off below `off`, and otherwise keeps its state."""
    state = False
    out = []
    for p, hi, lo in zip(prob, on, off, strict=True):
        if p > hi:
            state = True
        elif p < lo:
            state = False
        out.append(state)
    return pd.Series(out, index=prob.index)
