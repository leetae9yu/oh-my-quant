"""As-of Nasdaq market-cap concentration as a quarterly downside warning."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes


@dataclass(frozen=True, slots=True)
class ConcentrationMonth:
    funding: pd.Timestamp
    share: float
    warning: bool
    price_trend: bool | None
    loss_event: bool | None
    label_end: pd.Timestamp | None


def monthly_concentration(
    qqq_returns: pd.Series, shares: pd.DataFrame,
    first_month: str, last_month: str,
) -> dict[str, ConcentrationMonth]:
    """Flag top-ten cap share >=120% of the same known month one year ago."""
    closes = pd.DatetimeIndex(qqq_returns.index)
    returns = qqq_returns.to_numpy(dtype=float)
    if not closes.is_unique or not np.isfinite(returns).all():
        raise ValueError("Incomplete or duplicate QQQ sessions")
    dated = shares.set_index(pd.to_datetime(shares["session"]).dt.strftime("%Y-%m"))
    if not dated.index.is_unique:
        raise ValueError("Duplicate Nasdaq cap-concentration month")
    months: dict[str, ConcentrationMonth] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        current_key = f"{month - pd.DateOffset(months=1):%Y-%m}"
        lag_key = f"{month - pd.DateOffset(months=13):%Y-%m}"
        if current_key not in dated.index or lag_key not in dated.index:
            raise ValueError(f"Missing twelve-month Nasdaq cap comparison at {funding}")
        now = dated.loc[[current_key]].iloc[0]
        past = dated.loc[[lag_key]].iloc[0]
        current_close = kst_closes(pd.DatetimeIndex([now["session"]]))[0]
        prior_close = kst_closes(pd.DatetimeIndex([past["session"]]))[0]
        if current_close >= funding or prior_close >= funding:
            raise ValueError(f"Nasdaq cap observation unavailable before {funding}")
        if (
            now["selected"] != 500 or past["selected"] != 500
            or now["unique_shares"] != 500 or past["unique_shares"] != 500
        ):
            raise ValueError(f"Nasdaq cap cohort incomplete at {funding}")
        current_share, prior_share = float(now["share"]), float(past["share"])
        if not 0 < current_share <= 1 or not 0 < prior_share <= 1:
            raise ValueError(f"Nasdaq cap concentration outside (0, 1] at {funding}")
        buy = int(closes.searchsorted(funding, side="right"))
        trend = bool(np.prod(1 + returns[buy - 200:buy]) < 1) if buy >= 200 else None
        event: bool | None = None
        label_end: pd.Timestamp | None = None
        if buy + 63 <= len(closes):
            wealth = np.r_[1.0, np.cumprod(1 + returns[buy:buy + 63])]
            event = bool(np.min(wealth / np.maximum.accumulate(wealth) - 1) <= -0.15)
            label_end = closes[buy + 62]
        months[f"{month:%Y-%m}"] = ConcentrationMonth(
            funding, current_share, current_share >= 1.20 * prior_share,
            trend, event, label_end,
        )
    return months
