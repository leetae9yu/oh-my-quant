"""Compare one lagged SPY momentum switch with same-cash-flow DCA baselines.

Usage: uv run python -m scripts.run_first_quant
The 2000 cohort estimates pre-inception bond payouts; 2007 uses only real ETFs.
There are no intermediate sales or transaction costs in either cohort.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.risk_switch import DEFENSIVE, OFFENSIVE, monthly_regime_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

COMPARATORS = {
    "SPY100": PORTFOLIOS["SPY100"],
    "QQQ100": PORTFOLIOS["QQQ100"],
    "SPY40_QQQ40_GLD20": OFFENSIVE,
    "SPY40_GLD20_BIL40": DEFENSIVE,
    "SPY_63D_SWITCH": OFFENSIVE,
}

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "offensive_months", "defensive_months",
        "paid_krw", "terminal_krw", "xirr", "vol", "mdd", "cvar95",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        schedule = monthly_regime_weights(panel["SPX"], first, "2025-12-01")
        offensive_months = sum("QQQ" in target for target in schedule.values())
        for name, weights in COMPARATORS.items():
            plan = PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight",
                monthly_weights=schedule if name == "SPY_63D_SWITCH" else None,
            )
            result = run_portfolio_dca(market, plan)
            writer.writerow((
                basis, name,
                offensive_months if name == "SPY_63D_SWITCH" else "",
                len(schedule) - offensive_months if name == "SPY_63D_SWITCH" else "",
                result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95,
            ))
