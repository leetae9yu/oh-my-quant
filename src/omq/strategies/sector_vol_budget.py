"""Monthly sector allocation from previously observed KRW technology volatility."""

import numpy as np
import pandas as pd

LOOKBACK_SESSIONS = 63
ANNUAL_VOL_BUDGET = 0.20


def sector_volatility_weights(
    usd_returns: pd.DataFrame, usdkrw: pd.Series,
    first_month: str, last_month: str,
) -> dict[str, dict[str, float]]:
    """Allocate up to 100% to XLK and the balance to XLV at a 20% risk budget."""
    closes = pd.DatetimeIndex(usd_returns.index)
    tech = usd_returns["XLK"].to_numpy(dtype=float)
    fx = usdkrw.reindex(closes).to_numpy(dtype=float)
    if not np.isfinite(tech).all() or not np.isfinite(fx).all() or (fx <= 0).any():
        raise ValueError("Missing XLK total return or contemporaneous FX quote")
    krw = (1 + tech[1:]) * fx[1:] / fx[:-1] - 1
    schedule: dict[str, dict[str, float]] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        prior = int(closes.searchsorted(funding, side="left")) - 1
        if prior < 0:
            raise ValueError(f"No completed close before {funding}")
        weight = 0.0
        if prior >= LOOKBACK_SESSIONS:
            trailing = krw[prior - LOOKBACK_SESSIONS:prior]
            annual_vol = float(np.std(trailing, ddof=1) * np.sqrt(252))
            weight = min(1.0, ANNUAL_VOL_BUDGET / annual_vol) if annual_vol else 1.0
        schedule[f"{month:%Y-%m}"] = {"XLK": weight, "XLV": 1 - weight}
    return schedule
