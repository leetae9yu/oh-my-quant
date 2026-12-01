"""Test a QQQ crash classifier with a predeclared QQQ-or-BIL allocation.

Usage: uv run python -m scripts.run_qqq_risk
Training uses only labels whose next monthly buy close preceded KST funding.
"""

import csv
import sys

import numpy as np

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.qqq_risk import AGGRESSIVE, monthly_qqq_risk
from omq.strategies.risk_switch import OFFENSIVE, monthly_regime_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "defensive_months",
        "qqq_final_weight", "brier_2021_2025", "base_brier_2021_2025",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        classifier = monthly_qqq_risk(features, first, "2025-12-01")
        fallback = monthly_regime_weights(panel["SPX"], first, "2025-12-01")
        evaluated = [
            month for month in classifier.probabilities
            if "2021-01" <= month <= "2025-12" and month in classifier.crash_labels
        ]
        actual = np.array([classifier.crash_labels[month] for month in evaluated])
        probability = np.array([classifier.probabilities[month] for month in evaluated])
        prior_rate = float(np.mean([
            label for month, label in classifier.crash_labels.items()
            if month < "2021-01"
        ]))
        brier = float(np.mean((probability - actual) ** 2))
        base_brier = float(np.mean((prior_rate - actual) ** 2))
        comparators = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "SPY_63D_SWITCH": (OFFENSIVE, fallback),
            "QQQ_CRASH_TREE": (AGGRESSIVE, classifier.schedule),
        }
        for name, (weights, schedule) in comparators.items():
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight", monthly_weights=schedule,
            ))
            selected = name == "QQQ_CRASH_TREE"
            writer.writerow((
                basis, name, result.paid_krw, result.terminal_krw,
                result.xirr, result.vol, result.mdd, result.cvar95,
                sum(allocation == {"BIL": 1.0} for allocation in classifier.schedule.values()) if selected else "",
                result.final_weights["QQQ"] if selected else "",
                brier if selected else "", base_brier if selected else "",
            ))
