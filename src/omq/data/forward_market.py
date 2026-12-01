"""Splice public raw ETF closes into CRSP-style price and total returns."""

import pandas as pd

from omq.data.nasdaq_tail import ETFTail, TICKERS
from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import settlement_us_day


def observed_forward_fx(cached: pd.Series, raw: pd.DataFrame) -> pd.Series:
    """Splice newly observed USD/KRW quotes without changing the local cache."""
    quotes = raw.loc[raw["exrattpd"] == "AR"].pivot(
        index="date", columns="tocurd", values="exratd"
    )
    if not {"USD", "KRW"}.issubset(quotes.columns):
        raise ValueError("Missing observed USD or KRW Compustat FX quotes")
    observed = quotes[["USD", "KRW"]].dropna()
    if observed.empty or (observed <= 0).any().any():
        raise ValueError("Missing positive observed Compustat USD/KRW quotes")
    fresh = observed["KRW"].div(observed["USD"])
    fresh.index = kst_closes(pd.DatetimeIndex(fresh.index))
    overlap = cached.index.intersection(fresh.index)
    if (cached.loc[overlap] - fresh.loc[overlap]).abs().gt(1e-7).any():
        raise ValueError("Observed forward FX disagrees with cached historical quotes")
    return pd.concat([cached.loc[cached.index < fresh.index[0]], fresh]).sort_index()


def require_complete_fx(
    tail: ETFTail, last_month: pd.Timestamp, fx_us_dates: pd.DatetimeIndex,
) -> None:
    """Require observed FX on payment and settlement dates, not just a later quote."""
    end = last_month + pd.offsets.MonthEnd(0)
    distributions = tail.distributions.loc[tail.distributions["ex_date"] <= end]
    last_payment = distributions["pay_date"].max() if len(distributions) else end
    closes = tail.prices.loc[tail.prices["date"] <= end, "date"]
    if closes.empty:
        raise ValueError("No observed ETF close for settlement")
    settlement_day = settlement_us_day(
        pd.DatetimeIndex(closes).max().tz_localize("America/New_York")
    )
    required = max(settlement_day, last_payment)
    observed = fx_us_dates.normalize()
    if observed.empty:
        raise ValueError("No observed USD/KRW FX dates")
    last_fx_us_day = observed.max()
    if last_fx_us_day < required:
        raise ValueError(
            f"FX ends {last_fx_us_day:%Y-%m-%d} before settlement or "
            + f"distribution payment {required:%Y-%m-%d}"
        )
    missing_payments = pd.DatetimeIndex(distributions["pay_date"]).normalize().difference(
        observed
    )
    if len(missing_payments):
        raise ValueError(f"FX missing payment {missing_payments[0]:%Y-%m-%d}")
    if settlement_day not in observed:
        raise ValueError(f"FX missing settlement {settlement_day:%Y-%m-%d}")


def tail_returns(
    tail: ETFTail, last_historical_us_day: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Add each ex-date cash payout exactly once to raw price returns."""
    prices = tail.prices.pivot(index="date", columns="ticker", values="close")
    prices = prices.loc[:, list(TICKERS)].sort_index()
    if last_historical_us_day not in prices.index:
        raise ValueError("Missing the last CRSP close in the Nasdaq overlap")
    new = prices.index > last_historical_us_day
    if not new.any():
        raise ValueError("No new Nasdaq sessions")
    new_distributions = tail.distributions.loc[
        tail.distributions["ex_date"] > last_historical_us_day
    ]
    if new_distributions.duplicated(["ticker", "ex_date"]).any():
        raise ValueError("Ambiguous payment dates for an ETF ex-date")
    cash = new_distributions.pivot(
        index="ex_date", columns="ticker", values="amount"
    ).reindex(index=prices.index, columns=prices.columns, fill_value=0.0).fillna(0.0)
    prior = prices.shift(1)
    price_ret = prices.div(prior).sub(1).loc[new]
    total_ret = prices.add(cash).div(prior).sub(1).loc[new]
    if price_ret.isna().any().any() or total_ret.isna().any().any():
        raise ValueError("Missing Nasdaq close before a new trading session")
    payments = {
        ticker: new_distributions.loc[
            new_distributions["ticker"] == ticker, ["ex_date", "pay_date"]
        ].reset_index(drop=True)
        for ticker in TICKERS
    }
    price_ret.index = kst_closes(pd.DatetimeIndex(price_ret.index))
    total_ret.index = price_ret.index
    return price_ret, total_ret, payments
