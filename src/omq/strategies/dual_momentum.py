"""Causal defensive GLD rotation on two realized 63-session USD trends."""

import numpy as np
import pandas as pd

from omq.strategies.risk_switch import LOOKBACK_SESSIONS


def monthly_dual_momentum(
    usd_returns: pd.DataFrame, first_month: str, last_month: str,
) -> dict[str, dict[str, float]]:
    """Buy GLD only if QQQ's prior trend is negative and GLD's is positive."""
    closes = pd.DatetimeIndex(usd_returns.index)
    returns = usd_returns[["QQQ", "GLD"]].to_numpy(dtype=float)
    schedule: dict[str, dict[str, float]] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        buy = int(closes.searchsorted(funding, side="right"))
        if buy < LOOKBACK_SESSIONS:
            raise ValueError(f"No {LOOKBACK_SESSIONS}-session history before {funding}")
        qqq, gold = np.prod(
            1 + returns[buy - LOOKBACK_SESSIONS:buy], axis=0
        ) - 1
        schedule[f"{month:%Y-%m}"] = (
            {"GLD": 0.9, "BIL": 0.1}
            if qqq < 0 and gold > 0
            else {"QQQ": 0.9, "BIL": 0.1}
        )
    return schedule
