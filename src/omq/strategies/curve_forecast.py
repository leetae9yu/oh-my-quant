"""Causal monthly Treasury-yield-change forecast, before any trade rule."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.strategies.training_data import RidgePanel, monthly_samples


@dataclass(frozen=True, slots=True)
class CurveForecast:
    predictions: dict[str, float]
    targets: dict[str, float]
    trained_months: dict[str, int]


def forecast_20y_change(
    data: RidgePanel, first_month: str, last_month: str,
) -> CurveForecast:
    """Ridge(alpha=10) against a zero-change baseline; rates are percentage points."""
    samples = monthly_samples(data, first_month, last_month)
    closes = pd.DatetimeIndex(data.usd_returns.index)
    us_days = closes.tz_convert("America/New_York").tz_localize(None).normalize()
    raw = data.rates.set_index("date")[["3 Mo", "20 Yr"]]
    rates = raw.reindex(raw.index.union(us_days)).ffill().reindex(us_days).to_numpy(dtype=float)
    buys = [int(closes.searchsorted(day, side="right")) for day in samples.fundings]
    x = np.empty((len(buys), 4))
    labels = np.full(len(buys), np.nan)
    ends: list[pd.Timestamp | None] = [None] * len(buys)
    targets: dict[str, float] = {}
    for i, buy in enumerate(buys):
        prior = buy - 2
        if prior < 63 or prior >= len(closes):
            raise ValueError("Insufficient completed US sessions for Treasury features")
        x[i] = [
            rates[prior, 1] - rates[prior, 0],
            rates[prior, 1] - rates[prior - 21, 1],
            rates[prior, 1] - rates[prior - 63, 1],
            rates[prior, 0] - rates[prior - 21, 0],
        ]
        if i + 1 < len(buys) and buys[i + 1] - 2 < len(closes):
            finish = buys[i + 1] - 2
            labels[i] = rates[finish, 1] - rates[prior, 1]
            ends[i] = closes[finish]
            targets[f"{samples.months[i]:%Y-%m}"] = float(labels[i])
    predictions: dict[str, float] = {}
    trained: dict[str, int] = {}
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        eligible = [
            j for j, end in enumerate(ends[:i])
            if end is not None and end < samples.fundings[i]
        ]
        trained[key] = len(eligible)
        if len(eligible) < 60:
            continue
        training, y = x[eligible], labels[eligible]
        center, scale = training.mean(axis=0), training.std(axis=0)
        scale[scale == 0] = 1.0
        design = (training - center) / scale
        slopes = np.linalg.solve(
            design.T @ design + 10.0 * np.eye(4),
            design.T @ (y - y.mean()),
        )
        predictions[key] = float(y.mean() + (x[i] - center) / scale @ slopes)
    return CurveForecast(predictions, targets, trained)
