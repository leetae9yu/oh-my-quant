"""Stress full-history holdings rather than restarting accounts at each crisis.

Usage: uv run python -m scripts.check_crisis_paths
Episode returns are KRW time-weighted, excluding new monthly deposits.
"""

import csv
import sys

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.horizon_models import monthly_horizon_weights, qqq_hurdle_schedule
from omq.strategies.risk_switch import OFFENSIVE, monthly_regime_weights
from omq.strategies.spread_model import monthly_spread_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

EPISODES = {
    "dotcom": ("2000-03-01", "2002-10-31"),
    "gfc": ("2007-10-01", "2009-03-31"),
    "covid": ("2020-02-01", "2020-06-30"),
    "rates_2022": ("2022-01-01", "2022-12-31"),
}

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "episode", "portfolio", "sessions", "episode_twr",
        "episode_mdd", "worst_session_return",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        horizon = qqq_hurdle_schedule(
            monthly_horizon_weights(features, first, "2025-12-01")
        )
        guarded = {
            month: target if len(target) > 1 else {
                next(iter(target)): 0.9, "BIL": 0.1,
            }
            for month, target in horizon.items()
        }
        policies = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "SPY_63D_SWITCH": (
                OFFENSIVE, monthly_regime_weights(panel["SPX"], first, "2025-12-01")
            ),
            "QQQ_HURDLE_BIL10": (OFFENSIVE, guarded),
            "GLD_QQQ_SPREAD_HGB": (
                {"QQQ": 1.0},
                monthly_spread_weights(features, first, "2025-12-01").schedule,
            ),
        }
        for name, (weights, schedule) in policies.items():
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", rebalance="sell_rebalance",
                monthly_weights=schedule, transaction_cost=0.001,
                fx_spread=0.001,
            ))
            us_days = pd.DatetimeIndex(result.daily_twr_krw.index).tz_convert(
                "America/New_York"
            ).tz_localize(None)
            for episode, (start, end) in EPISODES.items():
                days = (us_days >= pd.Timestamp(start)) & (us_days <= pd.Timestamp(end))
                if not days.any():
                    continue
                daily = result.daily_twr_krw.to_numpy(dtype=float)[days]
                wealth = np.r_[1.0, np.cumprod(1 + daily)]
                writer.writerow((
                    basis, episode, name, len(daily), wealth[-1] - 1,
                    (wealth / np.maximum.accumulate(wealth) - 1).min(),
                    daily.min(),
                ))
