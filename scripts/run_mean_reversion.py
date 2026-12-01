"""Compare an untrained 63-session mean-reversion rule with prior DCA baselines.

Usage: uv run python -m scripts.run_mean_reversion
The 2000 cohort estimates pre-inception distributions; 2007 uses actual ETFs.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.mean_reversion import RISK_TICKERS, monthly_mean_reversion_weights
from omq.strategies.risk_switch import monthly_regime_weights
from scripts.run_first_quant import COMPARATORS
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS, panel, proxied
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

STRATEGIES = {
    **COMPARATORS,
    "SPY40_QQQ40_BIL20": PORTFOLIOS["SPY40_QQQ40_BIL20"],
    "MEAN_REVERSION_63D": PORTFOLIOS["SPY40_QQQ40_BIL20"],
}

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "spy_months", "qqq_months",
        "tlt_months", "gld_months",
    ))
    for basis, first, market in (
        ("estimated_after_tax_with_proxies", "2000-01-01", estimated_market),
        ("observed_after_tax_real_etf", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        mean_reversion = monthly_mean_reversion_weights(proxied, first, "2025-12-01")
        momentum = monthly_regime_weights(panel["SPX"], first, "2025-12-01")
        for name, weights in STRATEGIES.items():
            schedule = (
                mean_reversion if name == "MEAN_REVERSION_63D"
                else momentum if name == "SPY_63D_SWITCH" else None
            )
            result = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight", monthly_weights=schedule,
            ))
            counts = (
                [sum(ticker in target for target in mean_reversion.values())
                 for ticker in RISK_TICKERS]
                if name == "MEAN_REVERSION_63D" else [""] * len(RISK_TICKERS)
            )
            writer.writerow((
                basis, name, result.paid_krw, result.terminal_krw,
                result.xirr, result.vol, result.mdd, result.cvar95, *counts,
            ))
