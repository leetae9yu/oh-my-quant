"""Buy the two weakest recent risk assets with new monthly cash only."""

import numpy as np
import pandas as pd

from omq.strategies.risk_switch import LOOKBACK_SESSIONS

RISK_TICKERS = ("SPY", "QQQ", "TLT", "GLD")


def monthly_mean_reversion_weights(
    daily_returns: pd.DataFrame,
    first_month: str,
    last_month: str,
) -> dict[str, dict[str, float]]:
    """Rank trailing USD total returns available at KST 09:00 on each funding day."""
    closes = pd.DatetimeIndex(daily_returns.index)
    returns = daily_returns.loc[:, list(RISK_TICKERS)].to_numpy(dtype=float)
    schedule: dict[str, dict[str, float]] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(
            hours=9
        )
        buy = int(closes.searchsorted(funding, side="right"))
        if buy < LOOKBACK_SESSIONS:
            raise ValueError(f"No {LOOKBACK_SESSIONS}-session history before {funding}")
        trailing = np.prod(1 + returns[buy - LOOKBACK_SESSIONS:buy], axis=0) - 1
        losers = np.argsort(trailing, kind="stable")[:2]
        schedule[f"{month:%Y-%m}"] = {
            RISK_TICKERS[int(losers[0])]: 0.4,
            RISK_TICKERS[int(losers[1])]: 0.4,
            "BIL": 0.2,
        }
    return schedule
