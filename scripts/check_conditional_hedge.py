"""Evaluate one fixed conditional hedge before considering costed DCA.

Usage: uv run python -m scripts.check_conditional_hedge
"""

import csv
import sys

from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, PortfolioResult, run_portfolio_dca,
)
from omq.strategies.conditional_hedge import HEDGES, HedgeResult, monthly_conditional_hedge
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

COHORTS = (
    ("estimated_proxy_2000", "2000-01-01", estimated_market),
    ("actual_etf_2007", "2007-06-01", MARKETS["after_tax_real_etf"]),
)
BLOCKS = (("2021_2023", "2021-01", "2023-12"), ("2024_2025", "2024-01", "2025-11"))


def _mse(result: HedgeResult, start: str, end: str, asset: int) -> tuple[int, float, float]:
    months = [
        month for month in result.predictions
        if start <= month <= end and month in result.targets
    ]
    if not months:
        raise ValueError(f"No matured predictions in {start}..{end}")
    model = sum(
        (result.predictions[month][asset] - result.targets[month][asset]) ** 2
        for month in months
    ) / len(months)
    naive = sum(
        (result.mean_predictions[month][asset] - result.targets[month][asset]) ** 2
        for month in months
    ) / len(months)
    return len(months), model, naive


def main() -> None:
    writer = csv.writer(sys.stdout)
    writer.writerow(("cohort", "block", "asset", "months", "ridge_mse", "mean_mse", "beats_mean"))
    forecasts: list[tuple[str, str, PortfolioMarket, HedgeResult]] = []
    passes = True
    for cohort, first, market in COHORTS:
        result = monthly_conditional_hedge(features, first, "2025-12-01")
        forecasts.append((cohort, first, market, result))
        for block, start, end in BLOCKS:
            for asset, ticker in enumerate(HEDGES):
                count, mse, naive = _mse(result, start, end, asset)
                passed = mse < naive
                passes &= passed
                writer.writerow((cohort, block, ticker, count, mse, naive, passed))
    if not passes:
        print("Predictive hypothesis rejected; costed DCA not run.", file=sys.stderr)
        return

    writer.writerow((
        "cohort", "portfolio", "paid_krw", "terminal_krw", "xirr", "vol", "mdd",
        "cvar95", "return_gate", "vol_gate", "mdd_gate", "cvar_gate",
    ))
    for cohort, first, market, forecast in forecasts:
        results: dict[str, PortfolioResult] = {}
        for name, weights, schedule in (
            ("SPY100", PORTFOLIOS["SPY100"], None),
            ("QQQ100", PORTFOLIOS["QQQ100"], None),
            ("CONDITIONAL_HEDGE", {"QQQ": 0.7, "BIL": 0.3}, forecast.schedule),
        ):
            results[name] = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=schedule,
                transaction_cost=0.001, fx_spread=0.001,
            ))
        spy, qqq = results["SPY100"], results["QQQ100"]
        for name, result in results.items():
            gates = (
                result.xirr > qqq.xirr,
                result.vol < spy.vol,
                result.mdd > spy.mdd,
                result.cvar95 > spy.cvar95,
            ) if name == "CONDITIONAL_HEDGE" else ("", "", "", "")
            writer.writerow((
                cohort, name, result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95, *gates,
            ))


if __name__ == "__main__":
    main()
