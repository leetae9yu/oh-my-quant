"""Test 12-month forecasts with quarterly taxed portfolio rotation.

Usage: uv run python -m scripts.run_horizon_models
This is an exploratory, past-only model; 2021-2025 has few matured labels.
"""

import csv
import sys

import numpy as np

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.horizon_models import (
    monthly_horizon_weights,
    qqq_hurdle_schedule,
    qqq_relative_gate_schedule,
    qqq_skill_gate_schedule,
    rate_shock_guard,
)
from omq.strategies.risk_switch import OFFENSIVE, monthly_regime_weights
from omq.strategies.training_data import monthly_samples
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "per_side_trade_and_fx_cost", "portfolio", "xirr", "vol", "mdd", "cvar95",
        "terminal_krw", "rebalance_sale_proceeds_krw", "capital_gains_tax_krw",
        "matured_test_labels", "mse_2021_2025", "mean_mse_2021_2025",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        horizon = monthly_horizon_weights(features, first, "2025-12-01")
        trend = monthly_regime_weights(panel["SPX"], first, "2025-12-01")
        hurdle = qqq_hurdle_schedule(horizon)
        relative = qqq_relative_gate_schedule(horizon, features.usd_returns)
        guarded = {
            month: target if len(target) > 1 else {
                next(iter(target)): 0.9, "BIL": 0.1,
            }
            for month, target in relative.items()
        }
        hurdle_guarded = {
            month: target if len(target) > 1 else {
                next(iter(target)): 0.9, "BIL": 0.1,
            }
            for month, target in hurdle.items()
        }
        skill = qqq_skill_gate_schedule(
            horizon, monthly_samples(features, first, "2025-12-01", horizon_months=12)
        )
        skill_guarded = {
            month: target if len(target) > 1 else {
                next(iter(target)): 0.9, "BIL": 0.1,
            }
            for month, target in skill.items()
        }
        rate_guarded = rate_shock_guard(horizon, features, hurdle_guarded)
        evaluated = [
            month for month in horizon.predictions
            if "2021-01" <= month <= "2025-12" and month in horizon.targets
        ]
        mse = float(np.mean([
            (np.array(horizon.predictions[month]) - horizon.targets[month]) ** 2
            for month in evaluated
        ]))
        naive = float(np.mean([
            (np.array(horizon.means[month]) - horizon.targets[month]) ** 2
            for month in evaluated
        ]))
        print(
            f"{basis}: first 12m model {horizon.first_model_month}; "
            + f"matured 2021-2025 quarterly labels {len(evaluated)}",
            file=sys.stderr,
        )
        comparators = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "SPY_63D_SWITCH": (OFFENSIVE, trend),
            "HORIZON12_QUARTERLY_TREE": (OFFENSIVE, horizon.schedule),
            "QQQ_HURDLE12_TREE": (OFFENSIVE, hurdle),
            "QQQ_HURDLE_BIL10": (OFFENSIVE, hurdle_guarded),
            "QQQ_RELATIVE_GATE_BIL10": (OFFENSIVE, guarded),
            "QQQ_RATE_GUARD_BIL10": (OFFENSIVE, rate_guarded),
            "QQQ_SKILL_GATE_BIL10": (OFFENSIVE, skill_guarded),
        }
        for cost in (0.0, 0.001):
            for name, (weights, schedule) in comparators.items():
                result = run_portfolio_dca(market, PortfolioPlan(
                    weights, first, "2025-12-01", monthly_krw=500_000,
                    rebalance="sell_rebalance", monthly_weights=schedule,
                    transaction_cost=cost, fx_spread=cost,
                ))
                selected = name in (
                    "HORIZON12_QUARTERLY_TREE", "QQQ_HURDLE12_TREE",
                    "QQQ_HURDLE_BIL10", "QQQ_RELATIVE_GATE_BIL10",
                    "QQQ_RATE_GUARD_BIL10",
                    "QQQ_SKILL_GATE_BIL10",
                )
                writer.writerow((
                    basis, cost, name, result.xirr, result.vol, result.mdd,
                    result.cvar95, result.terminal_krw,
                    result.rebalance_sale_proceeds_krw,
                    result.capital_gains_tax_krw,
                    len(evaluated) if selected else "",
                    mse if selected else "", naive if selected else "",
                ))
