"""Retrospective fixed XLV/XLK/QQQ KRW DCA frontier using observed ETF payouts.

Usage: uv run python -m scripts.check_xlv_mix
Selections here are fixed before looking at XLV cohort outcomes; this is not
independent forward evidence or a tuned allocation recommendation.
"""

from __future__ import annotations

import csv
import sys

import numpy as np
import pandas as pd

from omq.data import sources
from omq.data.panel import kst_closes
from omq.data.wrds_conn import connect
from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, make_market, run_portfolio_dca,
)
from scripts.run_portfolio_backtests import usdkrw
from scripts.run_taxed_dotcom_benchmarks import (
    actual_price, actual_total, pay_dates, price, total,
)

SECTORS = {"XLK": 86457, "XLV": 86451}
ALLOCATIONS = {
    "SPY100": {"SPY": 1.0},
    "QQQ100": {"QQQ": 1.0},
    "XLK100": {"XLK": 1.0},
    "XLV100": {"XLV": 1.0},
    "QQQ70_XLV30": {"QQQ": 0.7, "XLV": 0.3},
    "QQQ50_XLK25_XLV25": {"QQQ": 0.5, "XLK": 0.25, "XLV": 0.25},
    "QQQ40_XLK40_XLV20": {"QQQ": 0.4, "XLK": 0.4, "XLV": 0.2},
    "XLK70_XLV30": {"XLK": 0.7, "XLV": 0.3},
}


def observed_markets() -> tuple[PortfolioMarket, PortfolioMarket, pd.DataFrame]:
    """Load and reconcile dated sector payouts before building both markets."""
    with connect() as db:
        daily = sources.crsp_daily(db, SECTORS.values(), "1999-04-01", "2025-12-31")
        distributions = sources.crsp_ordinary_distributions(
            db, SECTORS.values(), "1999-04-01", "2025-12-31"
        )
    for ticker, permno in SECTORS.items():
        rows = daily.loc[daily["permno"] == permno].set_index("date")
        dated = pd.DatetimeIndex(rows.index)
        missing = price.index.difference(kst_closes(dated))
        payout = distributions.loc[distributions["permno"] == permno]
        ordinary = payout.groupby("ex_date")["amount"].sum().reindex(dated, fill_value=0)
        if (len(missing) or not dated.is_unique or not dated.is_monotonic_increasing
                or set(rows["ticker"].dropna()) != {ticker}
                or rows[["ret", "retx", "prc", "div"]].isna().any().any()
                or (rows["prc"] <= 0).any() or (rows[["ret", "retx"]] <= -1).any().any()
                or payout[["ex_date", "pay_date", "amount"]].isna().any().any()
                or (payout["pay_date"] < payout["ex_date"]).any()
                or len(pd.DatetimeIndex(payout["ex_date"]).difference(dated))
                or not np.allclose(ordinary.to_numpy(), rows["div"].to_numpy(),
                                   rtol=1e-5, atol=1e-6)):
            raise ValueError(f"Incomplete or unreconciled {ticker} CRSP ETF series")
        print(
            f"SOURCE {ticker} permno={permno} sessions={len(rows)} "
            f"distributions={len(payout)} first={dated[0]:%Y-%m-%d} "
            f"last={dated[-1]:%Y-%m-%d}",
            file=sys.stderr,
        )
    sector_price: dict[str, pd.Series] = {}
    sector_total: dict[str, pd.Series] = {}
    sector_pay = dict(pay_dates)
    for ticker, permno in SECTORS.items():
        rows = daily.loc[daily["permno"] == permno]
        aligned = rows.set_index(kst_closes(pd.DatetimeIndex(rows["date"]))).reindex(price.index)
        if aligned[["ret", "retx"]].isna().any().any():
            raise ValueError(f"{ticker} has missing DCA sessions")
        sector_price[ticker] = aligned["retx"]
        sector_total[ticker] = aligned["ret"]
        sector_pay[ticker] = distributions.loc[
            distributions["permno"] == permno, ["ex_date", "pay_date"]
        ]
    estimated = make_market(
        price.assign(**sector_price), total.assign(**sector_total), usdkrw, sector_pay
    )
    real = make_market(
        actual_price.assign(**sector_price),
        actual_total.assign(**sector_total),
        usdkrw, sector_pay,
    )
    return estimated, real, pd.DataFrame(sector_total)


def main() -> None:
    """Compare predeclared static allocations under matched costs and taxes."""
    estimated, real, _ = observed_markets()
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "allocation", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "above_qqq", "below_spy_vol",
        "below_spy_mdd", "below_spy_cvar95", "strict_all_four",
    ))
    successes: dict[str, set[str]] = {}
    for cohort, start, market in (
        ("estimated_tax_2000", "2000-01-01", estimated),
        ("actual_etf_2007", "2007-06-01", real),
    ):
        results = {
            label: run_portfolio_dca(market, PortfolioPlan(
                weights, start, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight", transaction_cost=0.001, fx_spread=0.001,
            ))
            for label, weights in ALLOCATIONS.items()
        }
        spy, qqq = results["SPY100"], results["QQQ100"]
        successes[cohort] = set()
        for label, result in results.items():
            passed = (
                result.xirr > qqq.xirr, result.vol < spy.vol,
                result.mdd > spy.mdd, result.cvar95 > spy.cvar95,
            )
            if all(passed):
                successes[cohort].add(label)
            writer.writerow((
                cohort, label, result.paid_krw, result.terminal_krw,
                result.xirr, result.vol, result.mdd, result.cvar95,
                *passed, all(passed),
            ))
        print(
            f"COHORT {cohort} SPY_vol={spy.vol:.6%} SPY_mdd={spy.mdd:.6%} "
            f"SPY_cvar={spy.cvar95:.6%} QQQ_xirr={qqq.xirr:.6%} "
            f"retrospective_strict={sorted(successes[cohort])}",
            file=sys.stderr,
        )
    print(
        "BOTH_COHORTS full-period fixed-mix strict names: "
        f"{sorted(successes['estimated_tax_2000'] & successes['actual_etf_2007'])}. "
        "No independent-forward, rolling-start or broker-fill validation is claimed.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
