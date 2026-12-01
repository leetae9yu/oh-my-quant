"""Quarterly, causal QQQ KRW volatility expansion forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.strategies.ridge_baseline import MIN_TRAIN_MONTHS
from omq.strategies.risk_switch import LOOKBACK_SESSIONS, monthly_regime_weights
from omq.strategies.training_data import RidgePanel, monthly_samples

ALPHA: Final = 1.0
EXPANSION_HURDLE: Final = 1.5
DEFAULT: Final = {"QQQ": 0.9, "BIL": 0.1}
DEFENSIVE: Final = {"BIL": 1.0}


@dataclass(frozen=True, slots=True)
class VolExpansionResult:
    schedule: dict[str, dict[str, float]]
    predictions: dict[str, float]
    means: dict[str, float]
    targets: dict[str, float]
    label_ends: dict[str, pd.Timestamp]
    trained_months: dict[str, int]


def monthly_vol_expansion_weights(
    data: RidgePanel, first_month: str, last_month: str
) -> VolExpansionResult:
    """Fit every three months using only 63-close labels mature at KST funding."""
    samples = monthly_samples(data, first_month, last_month)
    fallback = monthly_regime_weights(
        data.usd_returns["SPY"], first_month, last_month
    )
    closes = pd.DatetimeIndex(data.krw_returns.index)
    returns: NDArray[np.float64] = np.asarray(
        data.krw_returns[["QQQ", "SPY"]].to_numpy(dtype=float), dtype=float
    )
    features: NDArray[np.float64] = np.empty(
        (len(samples.months), samples.features.shape[1] + 4)
    )
    features[:, :8] = samples.features
    labels: NDArray[np.float64] = np.full(len(samples.months), np.nan)
    ends: list[pd.Timestamp | None] = [None] * len(samples.months)
    targets: dict[str, float] = {}
    label_ends: dict[str, pd.Timestamp] = {}
    for i, (month, funding) in enumerate(
        zip(samples.months, samples.fundings, strict=True)
    ):
        key = f"{month:%Y-%m}"
        buy = int(closes.searchsorted(funding, side="right"))
        for j, window in enumerate((21, LOOKBACK_SESSIONS)):
            features[i, 8 + 2 * j:10 + 2 * j] = (
                returns[buy - window:buy].std(axis=0, ddof=1) * np.sqrt(252)
            )
        prior = float(features[i, 10])  # 63-session QQQ KRW volatility.
        if buy + LOOKBACK_SESSIONS <= len(closes) and prior > 0:
            future = float(
                returns[buy:buy + LOOKBACK_SESSIONS, 0].std(ddof=1)
                * np.sqrt(252)
            )
            labels[i] = future / prior
            end = closes[buy + LOOKBACK_SESSIONS - 1]
            ends[i] = end
            targets[key] = float(labels[i])
            label_ends[key] = end

    schedule: dict[str, dict[str, float]] = {}
    predictions: dict[str, float] = {}
    means: dict[str, float] = {}
    trained_months: dict[str, int] = {}
    first_fit: int | None = None
    allocation = dict(DEFAULT)
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        eligible = [
            j for j, end in enumerate(ends[:i])
            if end is not None and end < samples.fundings[i]
        ]
        trained_months[key] = len(eligible)
        if len(eligible) < MIN_TRAIN_MONTHS:
            schedule[key] = fallback[key]
            continue
        if first_fit is None:
            first_fit = i
        if (i - first_fit) % 3 == 0:
            x = features[eligible]
            y = labels[eligible]
            center = x.mean(axis=0)
            scale = x.std(axis=0)
            scale[scale == 0] = 1.0
            design = (x - center) / scale
            slopes = np.linalg.solve(
                design.T @ design + ALPHA * np.eye(design.shape[1]),
                design.T @ (y - y.mean()),
            )
            predicted = float(y.mean() + (features[i] - center) / scale @ slopes)
            predictions[key] = predicted
            means[key] = float(y.mean())
            allocation = dict(DEFENSIVE if predicted > EXPANSION_HURDLE else DEFAULT)
        schedule[key] = allocation.copy()
    return VolExpansionResult(
        schedule, predictions, means, targets, label_ends, trained_months
    )
