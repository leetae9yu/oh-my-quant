"""Evaluate one three-month GLD-minus-QQQ quarterly rotation hypothesis.

Usage: uv run python -m scripts.run_quarter_spread
The 2000 cohort uses estimated pre-inception ETF tax/distribution proxies.
"""

import csv
import sys

import numpy as np

from omq.engine.portfolio_dca import PortfolioPlan, PortfolioResult, run_portfolio_dca
from omq.strategies.quarter_spread import quarterly_spread_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

COST = 0.001

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "xirr", "vol", "mdd", "cvar95",
        "terminal_krw", "interim_sales_krw", "tax_krw", "gld_months",
        "first_model_month", "matured_2021_2024_labels",
        "spread_mse_2021_2024", "past_mean_mse_2021_2024",
        "xirr_minus_qqq", "vol_minus_spy", "mdd_minus_spy",
        "cvar95_minus_spy",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        spread = quarterly_spread_weights(features, first, "2025-12-01")
        evaluated = [
            month for month in spread.predictions
            if "2021-01" <= month <= "2024-12" and month in spread.targets
        ]
        mse = float(np.mean([
            (spread.predictions[month] - spread.targets[month]) ** 2
            for month in evaluated
        ]))
        naive = float(np.mean([
            (spread.means[month] - spread.targets[month]) ** 2
            for month in evaluated
        ]))
        results: dict[str, PortfolioResult] = {}
        for name, weights, schedule in (
            ("SPY100", PORTFOLIOS["SPY100"], None),
            ("QQQ100", PORTFOLIOS["QQQ100"], None),
            ("GLD_QQQ_QUARTER_SPREAD", {"QQQ": 1.0}, spread.schedule),
        ):
            results[name] = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=schedule,
                transaction_cost=COST, fx_spread=COST,
            ))
        spy = results["SPY100"]
        qqq = results["QQQ100"]
        for name, result in results.items():
            selected = name == "GLD_QQQ_QUARTER_SPREAD"
            writer.writerow((
                basis, name, result.xirr, result.vol, result.mdd,
                result.cvar95, result.terminal_krw,
                result.rebalance_sale_proceeds_krw,
                result.capital_gains_tax_krw,
                sum("GLD" in target for target in spread.schedule.values()) if selected else "",
                spread.first_model_month if selected else "",
                len(evaluated) if selected else "",
                mse if selected else "", naive if selected else "",
                result.xirr - qqq.xirr if selected else "",
                result.vol - spy.vol if selected else "",
                result.mdd - spy.mdd if selected else "",
                result.cvar95 - spy.cvar95 if selected else "",
            ))
