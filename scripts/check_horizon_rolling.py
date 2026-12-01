"""Monthly-start 10/15-year strict gates for a costed exploratory policy.

Usage: uv run python -m scripts.check_horizon_rolling
Overlapping windows are not independent observations or success probabilities.
"""

from collections import defaultdict

import pandas as pd

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.horizon_models import (
    monthly_horizon_weights,
    qqq_hurdle_schedule,
)
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

COST = 0.001

if __name__ == "__main__":
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        horizon = monthly_horizon_weights(features, first, "2025-12-01")
        hurdle = qqq_hurdle_schedule(horizon)
        schedule = {
            month: target if len(target) > 1 else {
                next(iter(target)): 0.9, "BIL": 0.1,
            }
            for month, target in hurdle.items()
        }
        last = pd.Timestamp("2025-12-01")
        gates: dict[int, list[bool]] = defaultdict(list)
        gaps: dict[int, list[float]] = defaultdict(list)
        for years in (10, 15):
            last_start = last - pd.DateOffset(months=12 * years - 1)
            for begin in pd.date_range(first, last_start, freq="MS"):
                end = begin + pd.DateOffset(months=12 * years - 1)
                start_month, end_month = str(begin.date()), str(end.date())
                spy = run_portfolio_dca(market, PortfolioPlan(
                    PORTFOLIOS["SPY100"], start_month, end_month,
                    rebalance="sell_rebalance", transaction_cost=COST,
                    fx_spread=COST,
                ))
                qqq = run_portfolio_dca(market, PortfolioPlan(
                    PORTFOLIOS["QQQ100"], start_month, end_month,
                    rebalance="sell_rebalance", transaction_cost=COST,
                    fx_spread=COST,
                ))
                candidate = run_portfolio_dca(market, PortfolioPlan(
                    {"QQQ": 1.0}, start_month, end_month,
                    rebalance="sell_rebalance", monthly_weights=schedule,
                    transaction_cost=COST, fx_spread=COST,
                ))
                gates[years].append(
                    candidate.xirr > qqq.xirr
                    and candidate.vol < spy.vol
                    and candidate.mdd > spy.mdd
                    and candidate.cvar95 > spy.cvar95
                )
                gaps[years].append((candidate.xirr - qqq.xirr) * 100)
            print(
                f"{basis} {years}y: {sum(gates[years])}/{len(gates[years])} "
                f"strict passes with 10bp per ETF side and FX side; "
                f"median XIRR minus QQQ {pd.Series(gaps[years]).median():+.2f}pp; "
                f"best {max(gaps[years]):+.2f}pp",
                flush=True,
            )
