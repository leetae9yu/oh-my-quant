"""Point-in-time Nasdaq common-share participation versus QQQ downside."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes


@dataclass(frozen=True, slots=True)
class BreadthMonth:
    funding: pd.Timestamp
    down_fraction: float
    weak_majority: bool
    narrow_leadership: bool
    price_trend: bool | None
    loss_event: bool | None
    label_end: pd.Timestamp | None


def severe_warning(severe_count: int, complete_count: int) -> bool:
    """Compare severe losses against actually observed, not selected, shares."""
    return severe_count / complete_count >= 0.25


def monthly_nasdaq_breadth(
    qqq_returns: pd.Series, breadth: pd.DataFrame,
    first_month: str, last_month: str,
) -> dict[str, BreadthMonth]:
    """Build warnings from preceding Nasdaq month-end and future 63-day labels."""
    closes = pd.DatetimeIndex(qqq_returns.index)
    returns = qqq_returns.to_numpy(dtype=float)
    if not closes.is_unique or not np.isfinite(returns).all():
        raise ValueError("Incomplete or duplicate QQQ trading sessions")
    dated = breadth.set_index(pd.to_datetime(breadth["session"]).dt.strftime("%Y-%m"))
    if not dated.index.is_unique:
        raise ValueError("Duplicate Nasdaq breadth calendar month")
    months: dict[str, BreadthMonth] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        previous = f"{month - pd.DateOffset(months=1):%Y-%m}"
        if previous not in dated.index:
            raise ValueError(f"No completed Nasdaq breadth month for {funding}")
        row = dated.loc[[previous]].iloc[0]
        session = kst_closes(pd.DatetimeIndex([row["session"]]))[0]
        buy = int(closes.searchsorted(funding, side="right"))
        asof = int(closes.searchsorted(session))
        if asof < 20 or asof >= buy or closes[asof] != session:
            raise ValueError(f"Nasdaq breadth close not available before {funding}")
        if row["selected"] != 500 or row["unique_shares"] != 500 or row["complete"] < 475:
            raise ValueError(f"Nasdaq breadth coverage below 475/500 at {session}")
        fraction = float(row["decliners"] / row["complete"])
        past_qqq = float(np.prod(1 + returns[asof - 20:asof + 1]) - 1)
        trend = bool(np.prod(1 + returns[buy - 200:buy]) < 1) if buy >= 200 else None
        event: bool | None = None
        label_end: pd.Timestamp | None = None
        if buy + 63 <= len(closes):
            wealth = np.r_[1.0, np.cumprod(1 + returns[buy:buy + 63])]
            event = bool(np.min(wealth / np.maximum.accumulate(wealth) - 1) <= -0.15)
            label_end = closes[buy + 62]
        months[f"{month:%Y-%m}"] = BreadthMonth(
            funding, fraction, fraction >= 0.60,
            fraction > 0.50 and past_qqq > 0, trend, event, label_end,
        )
    return months
