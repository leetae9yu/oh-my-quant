"""Retrospective costed 252-session technology/healthcare rotation.

Usage: uv run python -m scripts.check_xlv_rotation
The 2000 cohort defaults to XLV until 252 completed sector returns exist.
This cold start and the two execution modes were chosen after earlier
historical experiments; neither supplies independent validation.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, Rebalance, run_portfolio_dca
from omq.strategies.sector_rotation import sector_relative_weights
from scripts.check_xlv_mix import observed_markets


def main() -> None:
    """Score the same dated USD signal under buy-only and buffered taxable sales."""
    estimated, real, usd_sectors = observed_markets()
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "allocation", "xirr", "vol", "mdd", "cvar95",
        "xlk_months", "switches", "interim_sales_krw",
        "return_gate", "vol_gate", "mdd_gate", "cvar_gate", "strict_all_four",
    ))
    for cohort, first, market in (
        ("estimated_tax_2000", "2000-01-01", estimated),
        ("actual_etf_2007", "2007-06-01", real),
    ):
        schedule = sector_relative_weights(usd_sectors, first, "2025-12-01")
        modes: tuple[tuple[str, Rebalance, float], ...] = (
            ("BUY_ONLY", "buy_underweight", 0.0),
            ("SELL_BAND_10PP", "sell_rebalance", 0.1),
        )
        benchmark = {}
        for ticker in ("SPY", "QQQ"):
            benchmark[ticker] = run_portfolio_dca(market, PortfolioPlan(
                {ticker: 1.0}, first, "2025-12-01",
                transaction_cost=0.001, fx_spread=0.001,
            ))
        selections = [next(iter(w)) for w in schedule.values()]
        for label, mode, band in modes:
            result = run_portfolio_dca(market, PortfolioPlan(
                {"XLV": 1.0}, first, "2025-12-01", monthly_krw=500_000,
                rebalance=mode, monthly_weights=schedule, sell_band=band,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            spy, qqq = benchmark["SPY"], benchmark["QQQ"]
            gates = (
                result.xirr > qqq.xirr, result.vol < spy.vol,
                result.mdd > spy.mdd, result.cvar95 > spy.cvar95,
            )
            writer.writerow((
                cohort, label, result.xirr, result.vol, result.mdd,
                result.cvar95, selections.count("XLK"),
                sum(a != b for a, b in zip(selections, selections[1:], strict=False)),
                result.rebalance_sale_proceeds_krw,
                *gates, all(gates),
            ))
            print(
                f"RESULT {cohort} {label} xirr={result.xirr:.6%} "
                f"vs_qqq={qqq.xirr:.6%} vol={result.vol:.6%} "
                f"vs_spy={spy.vol:.6%} mdd={result.mdd:.6%} "
                f"vs_spy={spy.mdd:.6%} cvar={result.cvar95:.6%} "
                f"vs_spy={spy.cvar95:.6%} gates={gates}",
                file=sys.stderr,
            )
    print(
        "RESULT_SCOPE Historical-only full cohorts, real ETF prices and dated "
        "ordinary distributions, 0.1% trade/FX sides and Korean annual tax. "
        "No independent forward or rolling-start validation.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
