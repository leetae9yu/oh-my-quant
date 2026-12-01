"""PoC screen for five fixed hypotheses that avoid selling the QQQ core.

Usage: uv run python -m scripts.check_next_hypotheses > out.csv
H1 December exemption harvesting, H2 2Y-rate regime hedge routing,
H3 hedge-asset trend selection, H4 BIL dry powder deployed in QQQ
drawdowns, H5 age-based glide path. Thresholds were fixed before running;
every result is a retrospective in-sample screen, not forward evidence.
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, PortfolioResult, run_portfolio_dca,
    strict_spy_qqq_gates,
)
from omq.strategies.hedge_routing import (
    core_with_hedge, dry_powder_schedule, glide_schedule, hedge_trend_schedule,
    rate_regime_schedule,
)
from scripts.run_portfolio_backtests import MARKETS, etf_frame
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market
from scripts.run_taxed_dotcom_benchmarks import total as estimated_total
from scripts.run_taxed_dotcom_benchmarks import yields

LAST = "2025-12-01"
HEDGES = ("GLD", "TLT", "BIL")
COHORTS: dict[str, tuple[str, PortfolioMarket]] = {
    "estimated_2000": ("2000-01-01", estimated_market),
    "actual_2007": ("2007-06-01", MARKETS["after_tax_real_etf"]),
}


def _variants(cohort: str) -> dict[str, PortfolioPlan]:
    first, market = COHORTS[cohort]
    total = estimated_total if cohort == "estimated_2000" else etf_frame("ret")
    base = PortfolioPlan(
        {"QQQ": 1.0}, first, LAST, monthly_krw=500_000,
        transaction_cost=0.001, fx_spread=0.001,
    )
    hedge_sell = replace(base, rebalance="sell_rebalance", sellable=HEDGES)
    static = core_with_hedge(0.8, {"GLD": 0.5, "BIL": 0.5})
    rate = rate_regime_schedule(market.closes, yields, first, LAST)
    trend = hedge_trend_schedule(total, first, LAST)
    powder = dry_powder_schedule(total, first, LAST)
    glide = glide_schedule(first, LAST)
    return {
        "SPY100": replace(base, weights={"SPY": 1.0}),
        "QQQ100": base,
        "H1_QQQ100_harvest": replace(base, harvest_exemption=True),
        "H1_QQQ80_GLD10_BIL10_harvest": replace(
            base, weights=static, harvest_exemption=True,
        ),
        "REF_QQQ80_GLD10_BIL10": replace(base, weights=static),
        "H2_rate_route_buyonly": replace(base, weights=static, monthly_weights=rate),
        "H2_rate_route_hedgesell": replace(
            hedge_sell, weights=static, monthly_weights=rate,
        ),
        "H3_hedge_trend_buyonly": replace(base, weights=static, monthly_weights=trend),
        "H3_hedge_trend_hedgesell": replace(
            hedge_sell, weights=static, monthly_weights=trend,
        ),
        "H4_dry_powder_bil_sell": replace(
            base, weights=static, monthly_weights=powder,
            rebalance="sell_rebalance", sellable=("BIL",),
        ),
        "H4_dry_powder_buyonly": replace(base, weights=static, monthly_weights=powder),
        "H5_glide_buyonly": replace(base, weights=static, monthly_weights=glide),
        "H5_glide_hedgesell": replace(
            hedge_sell, weights=static, monthly_weights=glide,
        ),
    }


def _run(job: tuple[str, str]) -> tuple[str, str, PortfolioResult]:
    cohort, name = job
    return cohort, name, run_portfolio_dca(COHORTS[cohort][1], _variants(cohort)[name])


def main() -> None:
    jobs = [(cohort, name) for cohort in COHORTS for name in _variants(cohort)]
    # Two workers keep the shared 4-core host well below 95% CPU.
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = {(c, n): r for c, n, r in pool.map(_run, jobs)}
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "variant", "xirr", "xirr_minus_qqq_pp", "vol", "mdd", "cvar95",
        "interim_sales_krw", "capital_gains_tax_krw", "final_qqq_weight",
        "beats_qqq", "vol_below_spy", "mdd_above_spy", "cvar_above_spy",
        "gates_passed",
    ))
    for cohort, name in jobs:
        result = results[(cohort, name)]
        spy, qqq = results[(cohort, "SPY100")], results[(cohort, "QQQ100")]
        gates = strict_spy_qqq_gates(result, spy, qqq)
        writer.writerow((
            cohort, name, f"{result.xirr:.6f}",
            f"{100 * (result.xirr - qqq.xirr):.3f}",
            f"{result.vol:.6f}", f"{result.mdd:.6f}", f"{result.cvar95:.6f}",
            round(result.rebalance_sale_proceeds_krw),
            round(result.capital_gains_tax_krw),
            f"{result.final_weights.get('QQQ', 0.0):.3f}",
            *gates, sum(gates),
        ))


if __name__ == "__main__":
    main()
