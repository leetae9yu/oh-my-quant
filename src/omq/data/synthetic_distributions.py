"""Estimated monthly bond-ETF payouts before inception, conditional on historical yields.

The synthetic total-return panel is unchanged. A payout transfers part of its
return into a receivable (then cash), rather than adding income to the panel.
TLT uses trailing three-year 20-year yields as a coupon-vintage approximation;
BIL uses trailing 90-day 3-month yields. The first observation has no prior
rate, so the initial partial month is not used for benchmark contributions.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

_RATE_MODELS = {"TLT": ("20 Yr", "1095D"), "BIL": ("3 Mo", "90D")}


def bond_distributions(
    closes: pd.DatetimeIndex,
    yields: pd.DataFrame,
    first_etf: Mapping[str, pd.Timestamp],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Return ex-date fractions and assumed pay dates for pre-inception months."""
    days = closes.tz_convert("America/New_York").tz_localize(None).normalize()
    months = days.to_period("M")
    gaps = pd.Series(days, index=closes).diff().dt.days.fillna(0) / 365
    rates = yields.set_index("date").sort_index()
    dividends = pd.DataFrame(0.0, index=closes, columns=list(first_etf))
    pay_dates: dict[str, pd.DataFrame] = {}

    for ticker in first_etf:
        column, window = _RATE_MODELS[ticker]
        rate = (rates[column] / 100).rolling(window).mean()
        daily = rate.reindex(rate.index.union(days)).ffill().reindex(days)
        accrued = daily.shift(1).fillna(0).to_numpy() * gaps.to_numpy()
        payouts: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for month in months.unique():
            ex = np.flatnonzero(months == month + 1)
            if len(ex) == 0:
                continue
            position = int(ex[0])
            if closes[position] >= first_etf[ticker]:
                continue
            dividends.loc[closes[position], ticker] = accrued[months == month].sum()
            payouts.append((days[position], days[position + 4]))
        pay_dates[ticker] = pd.DataFrame(payouts, columns=["ex_date", "pay_date"])
    return dividends, pay_dates
