"""Causal annual relative strength between observed technology and health ETFs."""

import numpy as np
import pandas as pd

LOOKBACK_SESSIONS = 252


def sector_relative_weights(
    usd_returns: pd.DataFrame, first_month: str, last_month: str,
) -> dict[str, dict[str, float]]:
    """Select the past 252-session winner, using XLV until history is sufficient."""
    closes = pd.DatetimeIndex(usd_returns.index)
    returns = usd_returns[["XLK", "XLV"]].to_numpy(dtype=float)
    schedule: dict[str, dict[str, float]] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        prior = int(closes.searchsorted(funding, side="left")) - 1
        if prior < 0:
            raise ValueError(f"No completed close before {funding}")
        winner = "XLV"
        if prior + 1 >= LOOKBACK_SESSIONS:
            trailing = returns[prior + 1 - LOOKBACK_SESSIONS:prior + 1]
            if not np.isfinite(trailing).all():
                raise ValueError(f"Missing sector return before {funding}")
            tech, health = np.prod(1 + trailing, axis=0)
            if tech > health:
                winner = "XLK"
        schedule[f"{month:%Y-%m}"] = {winner: 1.0}
    return schedule
