"""Test monthly sales, annual capital tax, and CPU allocation schedules.

Usage: uv run python -m scripts.run_sell_models
Costs are per ETF trade side and per external KRW/USD exchange side.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.cpu_models import monthly_model_weights
from omq.strategies.qqq_risk import AGGRESSIVE, monthly_qqq_risk
from omq.strategies.risk_switch import OFFENSIVE, monthly_regime_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "per_side_trade_and_fx_cost", "portfolio", "paid_krw", "terminal_krw",
        "xirr", "vol", "mdd", "cvar95", "rebalance_sale_proceeds_krw",
        "capital_gains_tax_krw", "qqq_final_weight",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        trend = monthly_regime_weights(panel["SPX"], first, "2025-12-01")
        tree = monthly_model_weights(features, first, "2025-12-01", "extra_trees")
        knn = monthly_model_weights(features, first, "2025-12-01", "knn")
        crash = monthly_qqq_risk(features, first, "2025-12-01")
        schedules = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "SPY_63D_SWITCH": (OFFENSIVE, trend),
            "EXTRA_TREES": (OFFENSIVE, tree.schedule),
            "KNN": (OFFENSIVE, knn.schedule),
            "QQQ_CRASH_TREE": (AGGRESSIVE, crash.schedule),
        }
        for cost in (0.0, 0.001):
            for name, (weights, schedule) in schedules.items():
                result = run_portfolio_dca(market, PortfolioPlan(
                    weights, first, "2025-12-01", monthly_krw=500_000,
                    rebalance="sell_rebalance", monthly_weights=schedule,
                    transaction_cost=cost, fx_spread=cost,
                ))
                writer.writerow((
                    basis, cost, name, result.paid_krw, result.terminal_krw,
                    result.xirr, result.vol, result.mdd, result.cvar95,
                    result.rebalance_sale_proceeds_krw,
                    result.capital_gains_tax_krw,
                    result.final_weights["QQQ"],
                ))
