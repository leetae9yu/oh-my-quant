"""Historical 63-session KRW volatility budget in observed XLK/XLV ETFs.

Usage: uv run python -m scripts.check_xlv_vol_budget
The 20% annual risk budget and 63 completed trading sessions are fixed here;
this is retrospective research following prior historical failures.
"""

import csv
import sys

from omq.engine.portfolio_dca import PortfolioPlan, Rebalance, run_portfolio_dca
from omq.strategies.sector_vol_budget import sector_volatility_weights
from scripts.check_xlv_mix import observed_markets
from scripts.run_portfolio_backtests import usdkrw


def main() -> None:
    """Use dated CRSP ordinary distributions and identical taxed KRW DCA controls."""
    estimated, real, usd_sectors = observed_markets()
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "mode", "xirr", "vol", "mdd", "cvar95",
        "mean_target_xlk", "rebalance_sales_krw",
        "return_gate", "vol_gate", "mdd_gate", "cvar_gate", "strict_all_four",
    ))
    for cohort, first, market in (
        ("estimated_tax_2000", "2000-01-01", estimated),
        ("actual_etf_2007", "2007-06-01", real),
    ):
        schedule = sector_volatility_weights(usd_sectors, usdkrw, first, "2025-12-01")
        benchmark = {
            ticker: run_portfolio_dca(market, PortfolioPlan(
                {ticker: 1.0}, first, "2025-12-01", monthly_krw=500_000,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            for ticker in ("SPY", "QQQ")
        }
        modes: tuple[tuple[str, Rebalance, float], ...] = (
            ("BUY_ONLY", "buy_underweight", 0.0),
            ("SELL_BAND_10PP", "sell_rebalance", 0.1),
        )
        for name, mode, band in modes:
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
                cohort, name, result.xirr, result.vol, result.mdd,
                result.cvar95, sum(w["XLK"] for w in schedule.values()) / len(schedule),
                result.rebalance_sale_proceeds_krw, *gates, all(gates),
            ))
            print(
                f"RESULT {cohort} {name} xirr={result.xirr:.6%} "
                f"vs_qqq={qqq.xirr:.6%} vol={result.vol:.6%} "
                f"vs_spy={spy.vol:.6%} mdd={result.mdd:.6%} "
                f"vs_spy={spy.mdd:.6%} cvar={result.cvar95:.6%} "
                f"vs_spy={spy.cvar95:.6%} gates={gates}",
                file=sys.stderr,
            )
    print(
        "RESULT_SCOPE Historical full-period cohorts only; exact dated ETF "
        "payments, 0.1% each trade/FX side and annual Korean capital tax. "
        "No forward or rolling-start success is implied.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
