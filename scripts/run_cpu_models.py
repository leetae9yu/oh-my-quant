"""First CPU model wave: fixed history-aware cold start, trees and KNN.

Usage: uv run python -m scripts.run_cpu_models
All models use completed labels only and identical after-tax KRW DCA cash flows.
"""

import csv
import sys

import numpy as np

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.cpu_models import ModelKind, ModelRun, monthly_model_weights
from omq.strategies.risk_switch import OFFENSIVE, monthly_regime_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "model_months",
        "mse_2021_2025", "mean_mse_2021_2025",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        fallback = monthly_regime_weights(panel["SPX"], first, "2025-12-01")
        models: dict[ModelKind, ModelRun] = {
            kind: monthly_model_weights(features, first, "2025-12-01", kind)
            for kind in ("extra_trees", "knn")
        }
        model_by_name = {
            "EXTRA_TREES": models["extra_trees"], "KNN": models["knn"]
        }
        comparators = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "SPY40_QQQ40_BIL20": (PORTFOLIOS["SPY40_QQQ40_BIL20"], None),
            "SPY_63D_SWITCH": (OFFENSIVE, fallback),
            "EXTRA_TREES": (OFFENSIVE, models["extra_trees"].schedule),
            "KNN": (OFFENSIVE, models["knn"].schedule),
        }
        for name, (weights, schedule) in comparators.items():
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight", monthly_weights=schedule,
            ))
            model = model_by_name.get(name)
            mse: float | str = ""
            naive: float | str = ""
            if model is not None:
                evaluated = [
                    month for month in model.predictions
                    if "2021-01" <= month <= "2025-12" and month in model.targets
                ]
                mse = float(np.mean([
                    (np.array(model.predictions[month]) - model.targets[month]) ** 2
                    for month in evaluated
                ]))
                naive = float(np.mean([
                    (np.array(model.means[month]) - model.targets[month]) ** 2
                    for month in evaluated
                ]))
            writer.writerow((
                basis, name, result.paid_krw, result.terminal_krw,
                result.xirr, result.vol, result.mdd, result.cvar95,
                len(model.predictions) if model is not None else "",
                mse, naive,
            ))
