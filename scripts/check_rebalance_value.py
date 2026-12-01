"""Compare two executable fixed-anchor DCA rebalancing rules after tax.

Usage: uv run python -m scripts.check_rebalance_value
This is a paired accounting diagnostic, not an upper bound on dynamic policies.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, Rebalance, run_portfolio_dca
from scripts.run_portfolio_backtests import MARKETS
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

ANCHOR = {"QQQ": 0.7, "TLT": 0.1, "GLD": 0.1, "BIL": 0.1}

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "policy", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "interim_sales_krw", "capital_tax_krw",
    ))
    for cohort, first, market in (
        ("estimated_after_tax_2000", "2000-01-01", estimated_market),
        ("actual_etf_2007", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        policies: tuple[tuple[str, dict[str, float], Rebalance], ...] = (
            ("SPY100", {"SPY": 1.0}, "sell_rebalance"),
            ("QQQ100", {"QQQ": 1.0}, "sell_rebalance"),
            ("ANCHOR_BUY_UNDERWEIGHT", ANCHOR, "buy_underweight"),
            ("ANCHOR_MONTHLY_SELL", ANCHOR, "sell_rebalance"),
        )
        for policy, weights, rebalance in policies:
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance=rebalance, transaction_cost=0.001, fx_spread=0.001,
            ))
            writer.writerow((
                cohort, policy, result.paid_krw, result.terminal_krw,
                result.xirr, result.vol, result.mdd, result.cvar95,
                result.rebalance_sale_proceeds_krw, result.capital_gains_tax_krw,
            ))
