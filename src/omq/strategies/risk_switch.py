"""One predeclared, buy-only allocation switch driven by prior SPY USD returns."""

import numpy as np
import pandas as pd

OFFENSIVE = {"SPY": 0.4, "QQQ": 0.4, "GLD": 0.2}
DEFENSIVE = {"SPY": 0.4, "GLD": 0.2, "BIL": 0.4}
LOOKBACK_SESSIONS = 63


def monthly_regime_weights(
    spy_returns: pd.Series,
    first_month: str,
    last_month: str,
) -> dict[str, dict[str, float]]:
    """Select weights using only SPY closes completed before KST 09:00 funding."""
    closes = pd.DatetimeIndex(spy_returns.index)
    returns = spy_returns.to_numpy(dtype=float)
    schedule: dict[str, dict[str, float]] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(
            hours=9
        )
        buy = int(closes.searchsorted(funding, side="right"))
        if buy < LOOKBACK_SESSIONS:
            raise ValueError(f"No {LOOKBACK_SESSIONS}-session history before {funding}")
        trailing = float(np.prod(1 + returns[buy - LOOKBACK_SESSIONS:buy]) - 1)
        schedule[f"{month:%Y-%m}"] = dict(OFFENSIVE if trailing > 0 else DEFENSIVE)
    return schedule
