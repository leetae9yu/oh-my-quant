"""Costed, after-tax volatility-expansion DCA against contemporary QQQ and SPY.

Usage: uv run python -m scripts.run_vol_expansion
The 2000 cohort estimates pre-inception bond distributions; 2007 uses actual ETFs.
"""

from __future__ import annotations

import csv
import sys

import numpy as np

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.vol_expansion import DEFAULT, monthly_vol_expansion_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market


def main() -> None:
    """Compare fixed baselines and one walk-forward model with identical costs."""
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "first_month", "last_month", "portfolio", "cost_per_etf_side",
        "cost_per_external_fx_side", "paid_krw", "terminal_krw",
        "xirr", "vol", "mdd", "cvar95", "capital_gains_tax_krw",
        "rebalance_sale_proceeds_krw", "matured_2021_24_forecasts",
        "mse_2021_24", "past_mean_mse_2021_24",
    ))
    for basis, first, market in (
        ("estimated_tax_with_proxies", "2000-01-01", estimated_market),
        ("actual_etf_after_tax", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        model = monthly_vol_expansion_weights(features, first, "2025-12-01")
        evaluated = [
            month for month in model.predictions
            if "2021-01" <= month <= "2024-12" and month in model.targets
        ]
        mse = float(np.mean([
            (model.predictions[month] - model.targets[month]) ** 2
            for month in evaluated
        ]))
        mean_mse = float(np.mean([
            (model.means[month] - model.targets[month]) ** 2
            for month in evaluated
        ]))
        print(
            f"{basis}: matured 2021-24 forecasts {len(evaluated)}, "
            + f"first fit {next(iter(model.predictions))}, "
            + f"MSE {mse:.6f}, past-only mean MSE {mean_mse:.6f}",
            file=sys.stderr,
        )
        for name, weights, monthly in (
            ("VOL_EXPANSION", DEFAULT, model.schedule),
            ("QQQ100", PORTFOLIOS["QQQ100"], None),
            ("SPY100", PORTFOLIOS["SPY100"], None),
        ):
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=monthly,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            selected = name == "VOL_EXPANSION"
            writer.writerow((
                basis, first[:7], "2025-12", name, 0.001, 0.001,
                result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95,
                result.capital_gains_tax_krw,
                result.rebalance_sale_proceeds_krw,
                len(evaluated) if selected else "",
                mse if selected else "", mean_mse if selected else "",
            ))


if __name__ == "__main__":
    main()
