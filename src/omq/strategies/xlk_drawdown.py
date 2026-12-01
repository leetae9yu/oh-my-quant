"""Fixed monthly XLK high-watermark defense with no fitted parameters."""

from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

LOOKBACK = 126
LOSS_TRIGGER = -0.20
AGGRESSIVE = {"XLK": 1.0}
DEFENSIVE = {"GLD": 0.6, "BIL": 0.4}


def monthly_xlk_drawdown_weights(
    xlk_usd_returns: pd.Series, first_month: str, last_month: str,
) -> dict[str, dict[str, float]]:
    """Use only XLK closes through buy-minus-two at each KST 09:00 funding."""
    closes = pd.DatetimeIndex(xlk_usd_returns.index)
    wealth: NDArray[np.float64] = np.cumprod(
        1 + xlk_usd_returns.to_numpy(dtype=float)
    )
    schedule: dict[str, dict[str, float]] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(
            hours=9
        )
        buy = int(closes.searchsorted(funding, side="right"))
        prior = buy - 2
        if prior < LOOKBACK - 1 or prior >= len(closes):
            raise ValueError(f"No {LOOKBACK}-close XLK history before {funding}")
        window = cast(
            list[float], wealth[prior - LOOKBACK + 1:prior + 1].tolist()
        )
        peak = max(window)
        drawdown = cast(float, wealth[prior]) / peak - 1
        schedule[f"{month:%Y-%m}"] = dict(
            DEFENSIVE if drawdown <= LOSS_TRIGGER else AGGRESSIVE
        )
    return schedule
