"""Predict next-month loss-weighted TLT/GLD KRW payoff above BIL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.strategies.risk_switch import LOOKBACK_SESSIONS, monthly_regime_weights
from omq.strategies.training_data import RidgePanel

HEDGES = ("TLT", "GLD")
MIN_LABELS = 60


@dataclass(frozen=True, slots=True)
class HedgeSamples:
    months: pd.DatetimeIndex
    fundings: list[pd.Timestamp]
    features: np.ndarray
    targets: np.ndarray
    label_ends: list[pd.Timestamp | None]

    def available(self, index: int) -> list[int]:
        """Require the final US close and its conservatively lagged FX quote."""
        return [
            j for j, end in enumerate(self.label_ends[:index])
            if end is not None and end < self.fundings[index]
        ]


@dataclass(frozen=True, slots=True)
class HedgeResult:
    schedule: dict[str, dict[str, float]]
    trained_months: dict[str, int]
    predictions: dict[str, tuple[float, float]]
    mean_predictions: dict[str, tuple[float, float]]
    targets: dict[str, tuple[float, float]]


def _payoff(spy: np.ndarray, excess: np.ndarray) -> np.ndarray:
    """Average daily excess payoff weighted by SPY's KRW losses."""
    loss = np.maximum(-spy, 0)
    total = float(loss.sum())
    if total == 0:
        return np.zeros(2)
    return loss @ excess / total


def hedge_samples(
    data: RidgePanel, first_month: str, last_month: str,
) -> HedgeSamples:
    """Construct features known at funding and labels known after lagged FX."""
    closes = pd.DatetimeIndex(data.usd_returns.index)
    krw = data.krw_returns.reindex(closes)
    spy = krw["SPY"].to_numpy(dtype=float)
    hedges = krw[list(HEDGES)].to_numpy(dtype=float)
    # The panel's KRW returns use as-of FX at each US close. CASH is a
    # different proxy, so reconstruct BIL from its own USD return instead.
    quotes = data.fx.dropna().sort_index()
    fx = quotes.reindex(quotes.index.union(closes)).ffill().reindex(closes)
    bil = ((1 + data.usd_returns["BIL"].reindex(closes)) * fx.div(fx.shift()).fillna(1) - 1).to_numpy(dtype=float)
    excess = hedges - bil[:, None]

    days = closes.tz_convert("America/New_York").tz_localize(None).normalize()
    raw_rates = data.rates.set_index("date")[["3 Mo", "20 Yr"]].sort_index()
    rates = raw_rates.reindex(raw_rates.index.union(days)).ffill().reindex(days).to_numpy(dtype=float)
    months = pd.date_range(first_month, last_month, freq="MS")
    fundings = [
        (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for month in months
    ]
    buys = [int(closes.searchsorted(funding, side="right")) for funding in fundings]
    features = np.empty((len(months), 6))
    targets = np.full((len(months), 2), np.nan)
    ends: list[pd.Timestamp | None] = [None] * len(months)
    for i, buy in enumerate(buys):
        prior = buy - 2
        if prior < LOOKBACK_SESSIONS or buy >= len(closes):
            raise ValueError(f"Insufficient completed US sessions for {fundings[i]}")
        window = slice(prior - LOOKBACK_SESSIONS + 1, prior + 1)
        negative = spy[window] < 0
        rising = np.diff(rates[prior - LOOKBACK_SESSIONS:prior + 1, 1]) > 0
        features[i] = [
            *_payoff(spy[window], excess[window]),
            float(np.mean(rising[negative])) if negative.any() else 0.0,
            rates[prior, 1] - rates[prior, 0],
            rates[prior, 1] - rates[prior - 21, 1],
            float(np.log(fx.iloc[prior] / fx.iloc[prior - 21])),
        ]
        if i + 1 < len(buys) and buys[i + 1] + 1 < len(closes):
            finish = buys[i + 1]
            targets[i] = _payoff(spy[buy + 1:finish + 1], excess[buy + 1:finish + 1])
            ends[i] = closes[finish + 1]
    return HedgeSamples(months, fundings, features, targets, ends)


def monthly_conditional_hedge(
    data: RidgePanel, first_month: str, last_month: str,
) -> HedgeResult:
    """Fit two fixed-alpha expanding forecasts after 60 matured monthly labels."""
    samples = hedge_samples(data, first_month, last_month)
    fallback = monthly_regime_weights(
        data.usd_returns["SPY"], first_month, last_month
    )
    schedule: dict[str, dict[str, float]] = {}
    trained: dict[str, int] = {}
    predictions: dict[str, tuple[float, float]] = {}
    means: dict[str, tuple[float, float]] = {}
    targets: dict[str, tuple[float, float]] = {}
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        if samples.label_ends[i] is not None:
            targets[key] = (float(samples.targets[i, 0]), float(samples.targets[i, 1]))
        eligible = samples.available(i)
        trained[key] = len(eligible)
        if len(eligible) < MIN_LABELS:
            schedule[key] = fallback[key]
            continue
        x, y = samples.features[eligible], samples.targets[eligible]
        center, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1.0
        design = (x - center) / scale
        slopes = np.linalg.solve(
            design.T @ design + 10.0 * np.eye(design.shape[1]),
            design.T @ (y - y.mean(axis=0)),
        )
        predicted = y.mean(axis=0) + (samples.features[i] - center) / scale @ slopes
        predictions[key] = (float(predicted[0]), float(predicted[1]))
        average = y.mean(axis=0)
        means[key] = (float(average[0]), float(average[1]))
        leader = int(np.argmax(predicted))
        asset = HEDGES[leader] if predicted[leader] > 0 else "BIL"
        schedule[key] = {"QQQ": 0.7, asset: 0.3}
    return HedgeResult(schedule, trained, predictions, means, targets)
