"""Point-in-time QQQ sell-pressure signals from secondary-market dollar volume."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class VolumeMonth:
    funding: pd.Timestamp
    concentration: bool | None
    burst: bool | None
    price_trend: bool | None
    loss_event: bool | None
    label_end: pd.Timestamp | None


def monthly_volume_pressure(
    qqq_returns: pd.Series, dollar_volume: pd.Series,
    first_month: str, last_month: str,
) -> dict[str, VolumeMonth]:
    """Use completed closes only; label a later 63-session 15% peak drawdown."""
    closes = pd.DatetimeIndex(qqq_returns.index)
    if not closes.equals(dollar_volume.index) or not closes.is_unique:
        raise ValueError("QQQ volume and total returns require identical unique sessions")
    returns = qqq_returns.to_numpy(dtype=float)
    volume = dollar_volume.to_numpy(dtype=float)
    if not np.isfinite(returns).all() or not np.isfinite(volume).all() or (volume <= 0).any():
        raise ValueError("Incomplete or invalid QQQ returns or dollar volume")
    anomalous = np.zeros(len(closes), dtype=bool)
    for t in range(63, len(closes)):
        anomalous[t] = volume[t] < 0.01 * np.median(volume[t - 63:t])
    months: dict[str, VolumeMonth] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        buy = int(closes.searchsorted(funding, side="right"))
        if buy < 84:
            raise ValueError(f"No 84 completed QQQ sessions before {funding}")
        concentration: bool | None = None
        burst: bool | None = None
        if not anomalous[buy - 63:buy].any():
            recent = returns[buy - 63:buy]
            traded = volume[buy - 63:buy]
            concentration = bool(traded[recent < 0].sum() / traded.sum() >= 0.60)
            bursts = sum(
                returns[t] <= -0.02
                and volume[t] >= 2 * np.median(volume[t - 63:t])
                for t in range(buy - 21, buy)
            )
            burst = bool(bursts >= 3)
        trend = bool(np.prod(1 + returns[buy - 200:buy]) < 1) if buy >= 200 else None
        event: bool | None = None
        label_end: pd.Timestamp | None = None
        if buy + 63 <= len(closes):
            wealth = np.r_[1.0, np.cumprod(1 + returns[buy:buy + 63])]
            event = bool(np.min(wealth / np.maximum.accumulate(wealth) - 1) <= -0.15)
            label_end = closes[buy + 62]
        months[f"{month:%Y-%m}"] = VolumeMonth(
            funding, concentration, burst, trend, event, label_end,
        )
    return months
