"""Print the 2000-01 through 2025-12 DCA benchmark cohort as CSV."""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS

BENCHMARKS = (
    "SPY100",
    "QQQ100",
    "SPY50_QQQ50",
    "SPY60_TLT40",
    "QQQ60_TLT40",
    "SPY40_QQQ40_GLD20",
    "SPY40_QQQ40_BIL20",
    "SPY25_TLT25_GLD25_BIL25",
)
FIELDS = (
    "portfolio", "paid_krw", "terminal_krw", "xirr", "vol", "mdd",
    "mean_annual_mdd", "cvar95",
)

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(FIELDS)
    for name in BENCHMARKS:
        plan = PortfolioPlan(
            PORTFOLIOS[name], "2000-01-01", "2025-12-01",
            monthly_krw=500_000, rebalance="buy_underweight",
            us_dividend_withholding=0.0, capital_gains_rate=0.0,
            korean_dividend_tax=False,
        )
        result = run_portfolio_dca(MARKETS["pre_tax_with_proxies"], plan)
        writer.writerow((
            name, result.paid_krw, result.terminal_krw, result.xirr,
            result.vol, result.mdd, result.mean_annual_mdd, result.cvar95,
        ))
