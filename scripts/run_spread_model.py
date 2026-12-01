"""Compare a boosted GLD-minus-QQQ forecast with prior costed allocations.

Usage: uv run python -m scripts.run_spread_model
FX and ETF trades each pay 10bp per external conversion/trade side.
"""

import csv
import sys

import numpy as np

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.horizon_models import monthly_horizon_weights, qqq_hurdle_schedule
from omq.strategies.spread_model import monthly_spread_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

COST = 0.001

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "xirr", "vol", "mdd", "cvar95",
        "terminal_krw", "interim_sales_krw", "tax_krw", "gld_months",
        "matured_test_labels", "spread_mse", "mean_spread_mse",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        spread = monthly_spread_weights(features, first, "2025-12-01")
        hurdle = qqq_hurdle_schedule(
            monthly_horizon_weights(features, first, "2025-12-01")
        )
        hurdle = {
            month: target if len(target) > 1 else {
                next(iter(target)): 0.9, "BIL": 0.1,
            }
            for month, target in hurdle.items()
        }
        evaluated = [
            month for month in spread.predictions
            if "2021-01" <= month <= "2025-12" and month in spread.targets
        ]
        mse = float(np.mean([
            (spread.predictions[month] - spread.targets[month]) ** 2
            for month in evaluated
        ]))
        naive = float(np.mean([
            (spread.means[month] - spread.targets[month]) ** 2
            for month in evaluated
        ]))
        print(
            f"{basis}: first spread model {spread.first_model_month}, "
            + f"{len(evaluated)} matured quarterly 2021-2025 labels",
            file=sys.stderr,
        )
        comparators = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "HORIZON12_BIL10": ({"QQQ": 1.0}, hurdle),
            "GLD_QQQ_SPREAD_HGB": ({"QQQ": 1.0}, spread.schedule),
        }
        for name, (weights, schedule) in comparators.items():
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=schedule,
                transaction_cost=COST, fx_spread=COST,
            ))
            selected = name == "GLD_QQQ_SPREAD_HGB"
            writer.writerow((
                basis, name, result.xirr, result.vol, result.mdd,
                result.cvar95, result.terminal_krw,
                result.rebalance_sale_proceeds_krw,
                result.capital_gains_tax_krw,
                sum("GLD" in target for target in spread.schedule.values()) if selected else "",
                len(evaluated) if selected else "",
                mse if selected else "", naive if selected else "",
            ))
