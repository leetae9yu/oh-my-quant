"""Check strict QQQ-return/SPY-risk gates across real-ETF 10/15-year starts.

Usage: uv run python -m scripts.check_rolling_models
Windows overlap heavily; counts measure starting-date sensitivity, not odds.
"""

from collections import defaultdict

import pandas as pd

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.cpu_models import monthly_model_weights
from omq.strategies.risk_switch import OFFENSIVE, monthly_regime_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel
from scripts.run_ridge_baseline import features

if __name__ == "__main__":
    market = MARKETS["after_tax_real_etf"]
    first = "2007-06-01"
    last = pd.Timestamp("2025-12-01")
    schedules = {
        "EXTRA_TREES": monthly_model_weights(features, first, str(last.date()), "extra_trees").schedule,
        "KNN": monthly_model_weights(features, first, str(last.date()), "knn").schedule,
        "SPY_63D_SWITCH": monthly_regime_weights(panel["SPX"], first, str(last.date())),
    }
    counts: dict[tuple[int, str], list[bool]] = defaultdict(list)
    return_gaps: dict[tuple[int, str], list[float]] = defaultdict(list)
    for years in (10, 15):
        last_start = last - pd.DateOffset(months=12 * years - 1)
        for begin in pd.date_range(first, last_start, freq="MS"):
            end = begin + pd.DateOffset(months=12 * years - 1)
            start_month, end_month = str(begin.date()), str(end.date())
            spy = run_portfolio_dca(
                market, PortfolioPlan(PORTFOLIOS["SPY100"], start_month, end_month)
            )
            qqq = run_portfolio_dca(
                market, PortfolioPlan(PORTFOLIOS["QQQ100"], start_month, end_month)
            )
            for name, schedule in schedules.items():
                candidate = run_portfolio_dca(
                    market, PortfolioPlan(
                        OFFENSIVE, start_month, end_month, monthly_weights=schedule
                    )
                )
                key = years, name
                counts[key].append(
                    candidate.xirr > qqq.xirr
                    and candidate.vol < spy.vol
                    and candidate.mdd > spy.mdd
                    and candidate.cvar95 > spy.cvar95
                )
                return_gaps[key].append((candidate.xirr - qqq.xirr) * 100)
        for name in schedules:
            key = years, name
            print(
                f"{years}y {name}: {sum(counts[key])}/{len(counts[key])} "
                f"strict passes; median XIRR minus QQQ "
                f"{pd.Series(return_gaps[key]).median():+.2f}pp; "
                f"best {max(return_gaps[key]):+.2f}pp"
            )
