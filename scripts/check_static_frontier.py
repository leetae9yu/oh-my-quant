"""Diagnostic: can fixed, unlevered ETF mixes reach both strict full-cohort gates?

Usage: uv run python -m scripts.check_static_frontier
This retrospective grid is a feasibility screen, never independent validation.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from scripts.run_portfolio_backtests import MARKETS
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

QQQ_FRACTIONS = (0.60, 0.70, 0.80, 0.90, 0.95)
HEDGES = {
    "BIL": {"BIL": 1.0},
    "TLT": {"TLT": 1.0},
    "GLD": {"GLD": 1.0},
    "SPY": {"SPY": 1.0},
    "HALF_GLD_BIL": {"GLD": 0.5, "BIL": 0.5},
}

if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "qqq_fraction", "hedge", "xirr", "xirr_minus_qqq_pp",
        "vol", "mdd", "cvar95", "below_spy_all_three", "strict_full_period",
    ))
    passes: dict[str, set[tuple[float, str]]] = {}
    for cohort, first, market in (
        ("estimated_after_tax_2000", "2000-01-01", estimated_market),
        ("actual_etf_2007", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        def replay(weights: dict[str, float]):
            return run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="buy_underweight", transaction_cost=0.001, fx_spread=0.001,
            ))

        spy, qqq = replay({"SPY": 1.0}), replay({"QQQ": 1.0})
        passes[cohort] = set()
        for fraction in QQQ_FRACTIONS:
            for hedge, allocation in HEDGES.items():
                weights = {"QQQ": fraction} | {
                    asset: (1 - fraction) * share
                    for asset, share in allocation.items()
                }
                result = replay(weights)
                low_risk = (
                    result.vol < spy.vol
                    and result.mdd > spy.mdd
                    and result.cvar95 > spy.cvar95
                )
                strict = low_risk and result.xirr > qqq.xirr
                if strict:
                    passes[cohort].add((fraction, hedge))
                writer.writerow((
                    cohort, fraction, hedge, result.xirr,
                    100 * (result.xirr - qqq.xirr),
                    result.vol, result.mdd, result.cvar95, low_risk, strict,
                ))
        print(
            f"{cohort}: SPY XIRR {spy.xirr:.6f}, QQQ XIRR {qqq.xirr:.6f}, "
            +
            f"strict full-period {len(passes[cohort])}/{len(QQQ_FRACTIONS) * len(HEDGES)}",
            file=sys.stderr,
        )
    common = passes["estimated_after_tax_2000"] & passes["actual_etf_2007"]
    print(
        f"Retrospective strict passes in BOTH cohorts: {sorted(common)}; "
        +
        "these are in-sample screens, not forward successes.",
        file=sys.stderr,
    )
