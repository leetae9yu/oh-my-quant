"""Audit public XLK closes and issuer cash against the CRSP boundary.

Nasdaq's historical endpoint retroactively split-normalizes XLK closes before
the issuer's 2025-12-05 2:1 split. It does not dividend-adjust later closes.
Only post-split 2025-12-31 anchors forward return construction.
"""

from dataclasses import dataclass
from datetime import date
from typing import cast

import numpy as np
import pandas as pd
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar

from omq.data.nasdaq_tail import ETFTail, issuer_dividends, nasdaq_prices
from omq.data.panel import kst_closes


@dataclass(frozen=True, slots=True)
class XLKForward:
    price: pd.Series
    total: pd.Series
    payments: pd.DataFrame


def collect_xlk(start: date, end: date) -> ETFTail:
    """Fetch issuer distributions and unadjusted Nasdaq closes in memory."""
    prices = nasdaq_prices("XLK", start, end)
    cash = issuer_dividends(start, end, ("XLK",))
    if cash[["ex_date", "pay_date", "amount"]].isna().any().any():
        raise ValueError("XLK issuer distribution has a missing field")
    if (cash["amount"] <= 0).any() or cash.duplicated(["ex_date"]).any():
        raise ValueError("Invalid or duplicate XLK issuer distribution")
    if not cash["ex_date"].isin(prices["date"]).all():
        raise ValueError("XLK issuer ex-date has no Nasdaq close")
    return ETFTail(prices, cash)


def audit_xlk(
    public: ETFTail, five: ETFTail, crsp: pd.DataFrame, payouts: pd.DataFrame,
    last_crsp: pd.Timestamp,
) -> XLKForward:
    """Require a matching December CRSP overlap and every common new session."""
    closes = public.prices.set_index("date")["close"].sort_index()
    if not closes.index.is_unique or (closes <= 0).any():
        raise ValueError("Duplicate or invalid XLK close")
    peer = five.prices.pivot(index="date", columns="ticker", values="close")
    if not peer.index.is_unique or peer.isna().any().any():
        raise ValueError("Five-ETF public sessions are not common")
    if not closes.index.equals(peer.index):
        raise ValueError("XLK and five-ETF public sessions are not continuous and common")
    historic = crsp.set_index("date").sort_index()
    overlap = closes.loc[(closes.index >= pd.Timestamp("2025-12-01")) &
                         (closes.index <= last_crsp)]
    observed = historic.loc[(historic.index >= pd.Timestamp("2025-12-01")) &
                            (historic.index <= last_crsp)]
    if not overlap.index.equals(observed.index) or last_crsp not in overlap.index:
        raise ValueError("Incomplete 2025 XLK CRSP overlap or missing prior close")
    # State Street's 2:1 split went ex on December 5. Audit all December
    # observations in their respective units, without re-scaling new returns.
    factors = np.where(overlap.index < pd.Timestamp("2025-12-05"), 2.0, 1.0)
    if not np.allclose(overlap.to_numpy() * factors, observed["prc"].abs().to_numpy(),
                       rtol=0, atol=0.011):
        raise ValueError("Nasdaq XLK split-normalized closes disagree with CRSP overlap")
    issuer = public.distributions.set_index("ex_date")["amount"].sort_index()
    dec_cash = issuer.loc[(issuer.index >= pd.Timestamp("2025-12-01")) &
                          (issuer.index <= last_crsp)]
    crsp_cash = payouts.set_index("ex_date")["amount"].sort_index()
    crsp_cash = crsp_cash.loc[(crsp_cash.index >= pd.Timestamp("2025-12-01")) &
                              (crsp_cash.index <= last_crsp)]
    if not dec_cash.index.equals(crsp_cash.index) or not np.allclose(
        dec_cash.to_numpy(), crsp_cash.to_numpy(), rtol=0, atol=0.000001,
    ):
        raise ValueError("XLK issuer cash disagrees with CRSP December distributions")
    daily_cash = observed.loc[observed["div"] > 0, "div"]
    if not daily_cash.index.equals(dec_cash.index) or not np.allclose(
        daily_cash.to_numpy(), dec_cash.to_numpy(), rtol=0, atol=0.000001,
    ):
        raise ValueError("XLK issuer cash disagrees with CRSP daily ordinary cash")
    new = closes.loc[closes.index > last_crsp]
    if new.empty or closes.index[closes.index < new.index[0]][-1] != last_crsp:
        raise ValueError("XLK first new day lacks the prior CRSP close")
    last_public = cast(pd.Timestamp, closes.index[-1])
    federal = USFederalHolidayCalendar().holidays(
        start=last_crsp, end=last_public, return_name=True,
    )
    closed = pd.DatetimeIndex(
        federal.loc[~federal.isin(
            ["Columbus Day", "Veterans Day", "Inauguration Day"]
        )].index
    ).union(pd.DatetimeIndex(GoodFriday.dates(last_crsp, last_public)))
    expected = pd.bdate_range(
        last_crsp + pd.Timedelta(days=1), last_public,
    ).difference(closed)
    if not new.index.equals(expected):
        raise ValueError("Missing or extra XLK/common US market session")
    cash = issuer.loc[issuer.index > last_crsp].reindex(new.index, fill_value=0.0)
    prior = closes.shift(1).loc[new.index]
    price = new.div(prior).sub(1)
    total = new.add(cash).div(prior).sub(1)
    if price.isna().any() or total.isna().any():
        raise ValueError("XLK forward session has no prior close")
    price.index = kst_closes(pd.DatetimeIndex(price.index))
    total.index = price.index
    payments = public.distributions.loc[
        public.distributions["ex_date"] > last_crsp, ["ex_date", "pay_date"]
    ].reset_index(drop=True)
    return XLKForward(price, total, payments)


def require_observed_fx(
    fx_us_dates: pd.DatetimeIndex, payment_dates: pd.Series,
    settlement_date: pd.Timestamp,
) -> None:
    """Reject a stale FX as-of quote for payment or final settlement."""
    required = pd.DatetimeIndex([*payment_dates, settlement_date]).normalize()
    missing = required.difference(fx_us_dates.normalize())
    if len(missing):
        raise ValueError(f"No observed USD/KRW FX on required date {missing[0]:%Y-%m-%d}")
