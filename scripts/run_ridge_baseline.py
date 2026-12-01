"""Walk-forward Ridge MSE return forecasts and after-tax KRW DCA comparisons.

Usage: uv run python -m scripts.run_ridge_baseline
The first 60 completed labels use fixed SPY40/QQQ40/BIL20 contributions.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.mean_reversion import monthly_mean_reversion_weights
from omq.strategies.ridge_baseline import FIXED_START, RidgePanel, monthly_ridge_weights
from omq.strategies.risk_switch import monthly_regime_weights
from scripts.run_mean_reversion import STRATEGIES
from scripts.run_portfolio_backtests import MARKETS, panel, proxied
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market
from scripts.run_taxed_dotcom_benchmarks import total as usd_total

ROOT = Path(__file__).resolve().parents[1]
krw = pd.read_parquet(ROOT / "data/processed/returns_krw.parquet")
krw = krw.rename(columns={"SPX": "SPY", "NDX": "QQQ", "LTT": "TLT", "GOLD": "GLD"})
fx = pd.read_parquet(ROOT / "data/processed/usdkrw.parquet")["usdkrw"]
rates = pd.read_parquet(ROOT / "data/raw/treasury_yields.parquet")
features = RidgePanel(usd_total, krw, fx, rates)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "ml_months", "cold_months",
        "first_ml_month", "mse_2021_2025", "mean_mse_2021_2025",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        ridge = monthly_ridge_weights(features, first, "2025-12-01")
        mean_reversion = monthly_mean_reversion_weights(proxied, first, "2025-12-01")
        momentum = monthly_regime_weights(panel["SPX"], first, "2025-12-01")
        evaluated = [
            month for month in ridge.predictions
            if "2021-01" <= month <= "2025-12" and month in ridge.targets
        ]
        squared = [
            (np.array(ridge.predictions[month]) - ridge.targets[month]) ** 2
            for month in evaluated
        ]
        mean_squared = [
            (np.array(ridge.mean_predictions[month]) - ridge.targets[month]) ** 2
            for month in evaluated
        ]
        mse = float(np.mean(squared))
        naive_mse = float(np.mean(mean_squared))
        print(
            f"{basis}: first ML month {next(iter(ridge.predictions))}, "
            + f"alpha counts {dict(Counter(ridge.alphas.values()))}; "
            + f"2021-2025 labels {len(evaluated)}",
            file=sys.stderr,
        )
        for name, weights in {**STRATEGIES, "RIDGE_MSE": FIXED_START}.items():
            schedule = (
                ridge.schedule if name == "RIDGE_MSE"
                else mean_reversion if name == "MEAN_REVERSION_63D"
                else momentum if name == "SPY_63D_SWITCH" else None
            )
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight", monthly_weights=schedule,
            ))
            is_model = name == "RIDGE_MSE"
            writer.writerow((
                basis, name, result.paid_krw, result.terminal_krw,
                result.xirr, result.vol, result.mdd, result.cvar95,
                len(ridge.predictions) if is_model else "",
                len(ridge.schedule) - len(ridge.predictions) if is_model else "",
                next(iter(ridge.predictions)) if is_model else "",
                mse if is_model else "", naive_mse if is_model else "",
            ))
