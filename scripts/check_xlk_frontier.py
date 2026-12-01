"""Screen an uninterrupted, observed technology ETF against the strict DCA gates.

Usage: uv run python -m scripts.check_xlk_frontier
This is a retrospective asset-universe probe, not an out-of-sample model.
"""

import csv
import sys

from omq.data import sources
from omq.data.xlk_market import with_observed_xlk
from omq.data.wrds_conn import connect
from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from scripts.run_portfolio_backtests import usdkrw
from scripts.run_taxed_dotcom_benchmarks import (
    actual_price, actual_total, pay_dates, price, total,
)

XLK_PERMNO = 86457
ALLOCATIONS = {
    "SPY100": {"SPY": 1.0},
    "QQQ100": {"QQQ": 1.0},
    "XLK100": {"XLK": 1.0},
    "XLK70_QQQ30": {"XLK": 0.7, "QQQ": 0.3},
    "QQQ70_XLK30": {"QQQ": 0.7, "XLK": 0.3},
    "XLK70_GLD30": {"XLK": 0.7, "GLD": 0.3},
    "XLK70_BIL30": {"XLK": 0.7, "BIL": 0.3},
}
if __name__ == "__main__":
    db = connect()
    try:
        daily = sources.crsp_daily(db, [XLK_PERMNO], "1999-04-01", "2025-12-31")
        payouts = sources.crsp_ordinary_distributions(
            db, [XLK_PERMNO], "1999-04-01", "2025-12-31"
        )
    finally:
        db.close()
    estimated = with_observed_xlk(price, total, usdkrw, pay_dates, daily, payouts)
    real = with_observed_xlk(actual_price, actual_total, usdkrw, pay_dates, daily, payouts)
    print(
        f"XLK observed={len(daily)} sessions; dated ordinary distributions={len(payouts)}",
        file=sys.stderr,
    )
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "portfolio", "paid_krw", "terminal_krw", "xirr", "vol",
        "mdd", "cvar95", "return_above_qqq", "vol_below_spy",
        "mdd_below_spy", "cvar95_below_spy", "strict_full_period",
    ))
    for cohort, first, market in (
        ("estimated_after_tax_2000", "2000-01-01", estimated),
        ("actual_etf_2007", "2007-06-01", real),
    ):
        results = {
            name: run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight", transaction_cost=0.001, fx_spread=0.001,
            ))
            for name, weights in ALLOCATIONS.items()
        }
        spy, qqq = results["SPY100"], results["QQQ100"]
        for name, result in results.items():
            gates = (
                result.xirr > qqq.xirr, result.vol < spy.vol,
                result.mdd > spy.mdd, result.cvar95 > spy.cvar95,
            )
            writer.writerow((
                cohort, name, result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95, *gates, all(gates),
            ))
