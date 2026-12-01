"""Prior-month Nasdaq median relative strength as a historical warning."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes


@dataclass(frozen=True, slots=True)
class RelativeStrengthMonth:
    funding: pd.Timestamp
    warning: bool
    price_trend: bool | None
    loss_event: bool | None
    label_end: pd.Timestamp | None


def monthly_relative_strength(
    qqq_returns: pd.Series, relative: pd.DataFrame,
    first_month: str, last_month: str,
) -> dict[str, RelativeStrengthMonth]:
    """Use past 63-day returns only; label the next 63 sessions separately."""
    closes = pd.DatetimeIndex(qqq_returns.index)
    returns = qqq_returns.to_numpy(dtype=float)
    if not closes.is_unique or not np.isfinite(returns).all():
        raise ValueError("Incomplete or duplicate QQQ trading sessions")
    dated = relative.set_index(pd.to_datetime(relative["session"]).dt.strftime("%Y-%m"))
    if not dated.index.is_unique:
        raise ValueError("Duplicate Nasdaq relative-strength calendar month")
    months: dict[str, RelativeStrengthMonth] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        previous = f"{month - pd.DateOffset(months=1):%Y-%m}"
        if previous not in dated.index:
            raise ValueError(f"No completed Nasdaq relative-strength month for {funding}")
        row = dated.loc[[previous]].iloc[0]
        session = kst_closes(pd.DatetimeIndex([row["session"]]))[0]
        buy = int(closes.searchsorted(funding, side="right"))
        asof = int(closes.searchsorted(session))
        if asof < 62 or asof >= buy or closes[asof] != session:
            raise ValueError(f"Nasdaq relative-strength close not available before {funding}")
        if row["selected"] != 500 or row["unique_shares"] != 500 or row["complete"] < 475:
            raise ValueError(f"Nasdaq 63-day coverage below 475/500 at {session}")
        past_qqq = float(np.prod(1 + returns[asof - 62:asof + 1]) - 1)
        warning = bool(float(row["median_return"]) - past_qqq <= -0.10)
        trend = bool(np.prod(1 + returns[buy - 200:buy]) < 1) if buy >= 200 else None
        event: bool | None = None
        label_end: pd.Timestamp | None = None
        if buy + 63 <= len(closes):
            wealth = np.r_[1.0, np.cumprod(1 + returns[buy:buy + 63])]
            event = bool(np.min(wealth / np.maximum.accumulate(wealth) - 1) <= -0.15)
            label_end = closes[buy + 62]
        months[f"{month:%Y-%m}"] = RelativeStrengthMonth(
            funding, warning, trend, event, label_end,
        )
    return months
