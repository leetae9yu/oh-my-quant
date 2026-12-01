"""Turn a simulated factor path into a PortfolioMarket for the DCA engine.

Asset mapping (daily): SPY and QQQ total returns come from the market and
growth factors; GLD from gold minus its fee; BIL, TLT and QLD from the
structural formulas using the simulated 3M/20Y yield levels. Taxable
distributions use fixed yields paid quarterly (SPY, QQQ, QLD) or monthly
(BIL, TLT, where the coupon is the prevailing yield). USD/KRW is the
simulated FX path. Calendar: consecutive US business days from `first_day`.
"""

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket, make_market
from omq.models.factors import FactorModel, yield_paths
from omq.models.structural import bill_return, bond_fund_return, leveraged_return

FEES = {"BIL": 0.00135, "TLT": 0.0015, "QLD": 0.0095, "GLD": 0.004}
QLD_SPREAD = 0.005552
TLT_MATURITY = 25.0
EQUITY_YIELD = {"SPY": 0.017, "QQQ": 0.007, "QLD": 0.002}
TICKERS = ("SPY", "QQQ", "TLT", "GLD", "BIL", "QLD")


def asset_returns(
    model: FactorModel, factors: np.ndarray, start_yields: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Daily total returns per ticker and the yield levels (row 0 = start)."""
    levels = np.vstack([start_yields, yield_paths(model, factors[:, 2:4], start_yields)])
    dt = np.r_[np.nan, np.full(len(factors), 1 / 252)]
    spy = np.r_[np.nan, np.expm1(factors[:, 0])]
    qqq = np.r_[np.nan, np.expm1(factors[:, 0] + factors[:, 1])]
    returns = {
        "SPY": spy,
        "QQQ": qqq,
        "GLD": np.r_[np.nan, np.expm1(factors[:, 4]) - FEES["GLD"] / 252],
        "BIL": bill_return(levels[:, 0], dt, FEES["BIL"]),
        "TLT": bond_fund_return(levels[:, 1], dt, FEES["TLT"], TLT_MATURITY),
        "QLD": leveraged_return(qqq, levels[:, 0], dt, 2.0, FEES["QLD"], QLD_SPREAD),
    }
    return returns, levels


def _payout_days(days: pd.DatetimeIndex, months: tuple[int, ...]) -> np.ndarray:
    """Position of the first session of each listed calendar month."""
    stamp = days.year.to_numpy() * 12 + days.month.to_numpy()
    first = np.flatnonzero(np.r_[True, stamp[1:] != stamp[:-1]])
    return first[np.isin(days.month.to_numpy()[first], months)]


def build_market(
    model: FactorModel, factors: np.ndarray, start_yields: np.ndarray,
    start_fx: float, first_day: str, calendar: pd.DatetimeIndex | None = None,
) -> PortfolioMarket:
    """PortfolioMarket on `calendar` (US days, first = start) or plain business days."""
    returns, levels = asset_returns(model, factors, start_yields)
    days = (
        pd.bdate_range(first_day, periods=len(factors) + 1) if calendar is None
        else calendar
    )
    if len(days) != len(factors) + 1:
        raise ValueError("Calendar must hold the start day plus one day per factor row")
    closes = kst_closes(days)
    total = np.column_stack([returns[t] for t in TICKERS])[1:]
    price = total.copy()
    pay: dict[str, pd.DataFrame] = {}
    monthly = _payout_days(days, tuple(range(1, 13)))
    quarterly = _payout_days(days, (3, 6, 9, 12))
    for column, ticker in enumerate(TICKERS):
        ex = quarterly if ticker in EQUITY_YIELD else monthly
        ex = ex[(ex >= 1) & (ex < len(days) - 5)]
        if ticker == "GLD" or len(ex) == 0:
            continue
        if ticker in EQUITY_YIELD:
            amounts = np.full(len(ex), EQUITY_YIELD[ticker] / 4)
        else:
            rate = levels[ex - 1, 0 if ticker == "BIL" else 1]
            amounts = np.maximum(rate - FEES[ticker], 0.0) / 12
        price[ex - 1, column] -= amounts
        pay[ticker] = pd.DataFrame({"ex_date": days[ex], "pay_date": days[ex + 4]})
    fx = pd.Series(
        start_fx * np.exp(np.r_[0.0, np.cumsum(factors[:, 5])]), index=closes,
    )
    index = closes[1:]
    return make_market(
        pd.DataFrame(price, index=index, columns=list(TICKERS)),
        pd.DataFrame(total, index=index, columns=list(TICKERS)), fx, pay,
    )
