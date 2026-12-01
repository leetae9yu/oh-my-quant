"""One prespecified 63-session dual-momentum GLD hedge under costed KRW DCA.

Usage: uv run python -m scripts.run_dual_momentum
This retrospective test is not an independent 2026 validation.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.dual_momentum import monthly_dual_momentum
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "portfolio", "xirr", "vol", "mdd", "cvar95",
        "terminal_krw", "gld_months", "rebalance_sale_proceeds_krw",
    ))
    for cohort, first, market in (
        ("estimated_after_tax_2000", "2000-01-01", estimated_market),
        ("actual_etf_2007", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        schedule = monthly_dual_momentum(
            features.usd_returns, first, "2025-12-01"
        )
        policies = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "QQQ_GLD_DUAL_63D": ({"QQQ": 1.0}, schedule),
        }
        for name, (weights, monthly_weights) in policies.items():
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=monthly_weights,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            writer.writerow((
                cohort, name, result.xirr, result.vol, result.mdd,
                result.cvar95, result.terminal_krw,
                sum(target.get("GLD", 0.0) > 0.5 for target in schedule.values())
                if monthly_weights is not None else "",
                result.rebalance_sale_proceeds_krw,
            ))
