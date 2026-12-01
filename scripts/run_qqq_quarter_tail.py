"""Run one fixed QQQ three-month downside-event experiment.

Usage: uv run python -m scripts.run_qqq_quarter_tail
The 2000 cohort includes estimated pre-inception BIL payouts and taxes.
The 2021-24 Brier comparison scores matured quarterly decisions, not 2026.
"""

import csv
import sys

import numpy as np

from omq.engine.portfolio_dca import PortfolioPlan, PortfolioResult, run_portfolio_dca
from omq.strategies.qqq_quarter_tail import (
    DEFAULT,
    DEFENSIVE,
    quarterly_qqq_tail_weights,
)
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market


def main() -> None:
    """Score matured forecasts and print matched, costed KRW DCA comparisons."""
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "rebalance_sales_krw", "capital_tax_krw",
        "first_model_month", "defensive_months", "matured_2021_2024_forecasts",
        "brier_2021_2024", "expanding_frequency_brier_2021_2024",
        "brier_below_frequency", "xirr_above_qqq",
        "vol_below_spy", "mdd_below_spy", "cvar95_below_spy",
        "all_xirr_vol_mdd_cvar95_gates",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        tail = quarterly_qqq_tail_weights(features, first, "2025-12-01")
        evaluated = [
            month for month in tail.probabilities
            if "2021-01" <= month <= "2024-12" and month in tail.labels
        ]
        actual = np.array([tail.labels[month] for month in evaluated], dtype=float)
        predicted = np.array([tail.probabilities[month] for month in evaluated])
        frequency = np.array([tail.frequencies[month] for month in evaluated])
        brier = float(np.mean((predicted - actual) ** 2))
        baseline_brier = float(np.mean((frequency - actual) ** 2))
        results: dict[str, PortfolioResult] = {}
        for name, weights, schedule in (
            ("SPY100", PORTFOLIOS["SPY100"], None),
            ("QQQ100", PORTFOLIOS["QQQ100"], None),
            ("QQQ_QUARTER_TAIL", DEFAULT, tail.schedule),
        ):
            results[name] = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=schedule,
                transaction_cost=.001, fx_spread=.001,
            ))
        spy, qqq = results["SPY100"], results["QQQ100"]
        for name, result in results.items():
            selected = name == "QQQ_QUARTER_TAIL"
            gates = (
                result.xirr > qqq.xirr,
                result.vol < spy.vol, result.mdd > spy.mdd,
                result.cvar95 > spy.cvar95,
            )
            writer.writerow((
                basis, name, result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95,
                result.rebalance_sale_proceeds_krw, result.capital_gains_tax_krw,
                tail.first_model_month if selected else "",
                sum(weights == DEFENSIVE for weights in tail.schedule.values()) if selected else "",
                len(evaluated) if selected else "",
                brier if selected else "", baseline_brier if selected else "",
                brier < baseline_brier if selected else "",
                *(gate if selected else "" for gate in gates),
                all(gates) if selected else "",
            ))


if __name__ == "__main__":
    main()
