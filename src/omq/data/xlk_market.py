"""Attach an actually traded ETF to existing price, tax and FX market inputs."""

from collections.abc import Mapping

import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket, make_market


def with_observed_xlk(
    price_returns: pd.DataFrame,
    total_returns: pd.DataFrame,
    fx: pd.Series,
    pay_dates: Mapping[str, pd.DataFrame],
    daily: pd.DataFrame,
    payouts: pd.DataFrame,
) -> PortfolioMarket:
    """Reject gaps, keeping observed XLK returns and dated distributions intact."""
    rows = daily.set_index(kst_closes(pd.DatetimeIndex(daily["date"])))
    missing = price_returns.index.difference(rows.index)
    if not rows.index.is_unique or len(missing):
        raise ValueError(f"XLK is missing {len(missing)} required panel sessions")
    rows = rows.reindex(price_returns.index)
    if rows[["retx", "ret"]].isna().any().any():
        raise ValueError("XLK price or total return is missing")
    if payouts[["ex_date", "pay_date"]].isna().any().any():
        raise ValueError("XLK distribution lacks a payment date")
    return make_market(
        price_returns.assign(XLK=rows["retx"]),
        total_returns.assign(XLK=rows["ret"]),
        fx, dict(pay_dates, XLK=payouts[["ex_date", "pay_date"]]),
    )
