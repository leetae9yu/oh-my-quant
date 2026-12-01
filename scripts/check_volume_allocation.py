"""Costed, retrospective QQQ-to-BIL defense on QQQ traded-dollar warning.

Usage: uv run python -m scripts.check_volume_allocation
On a 63-session down-day-dollar-volume concentration >=60%, fund BIL100;
otherwise fund QQQ100. Unknown vendor-volume months cause no signal. These
rules were fixed before this costed test, but earlier history was inspected.
"""

import csv
import sys

from omq.engine.portfolio_dca import (
    PortfolioPlan, Rebalance, run_portfolio_dca, strict_spy_qqq_gates,
)
from omq.strategies.volume_pressure import monthly_volume_pressure
from scripts.check_volume_pressure import observed_qqq_dollar_volume
from scripts.run_portfolio_backtests import MARKETS
from scripts.run_taxed_dotcom_benchmarks import market as proxy_market
from scripts.run_taxed_dotcom_benchmarks import total


def main() -> None:
    """Compare the same taxed controls against two predeclared execution modes."""
    qqq = total["QQQ"]
    volume = observed_qqq_dollar_volume(qqq)
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "policy", "xirr", "vol", "mdd", "cvar95",
        "warning_months", "interim_sales_krw",
        "beats_qqq_xirr", "below_spy_vol", "below_spy_mdd",
        "below_spy_cvar95", "strict_all_four",
    ))
    for cohort, first, market in (
        ("estimated_2000", "2000-01-01", proxy_market),
        ("actual_etf_2007", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        observed = monthly_volume_pressure(qqq, volume, first, "2025-12-01")
        schedule = {
            month: ({"BIL": 1.0} if state.concentration is True else {"QQQ": 1.0})
            for month, state in observed.items()
        }
        alarms = [month for month, state in observed.items() if state.concentration is True]
        for crisis_year in ("2000", "2008", "2020", "2022"):
            print(
                f"ALERTS {cohort} {crisis_year} "
                f"{[month for month in alarms if month.startswith(crisis_year)]}",
                file=sys.stderr,
            )
        controls = {
            ticker: run_portfolio_dca(market, PortfolioPlan(
                {ticker: 1.0}, first, "2025-12-01",
                monthly_krw=500_000, transaction_cost=0.001, fx_spread=0.001,
            ))
            for ticker in ("SPY", "QQQ")
        }
        modes: tuple[tuple[str, Rebalance], ...] = (
            ("BUY_ONLY", "buy_underweight"),
            ("MONTHLY_SELL", "sell_rebalance"),
        )
        for name, mode in modes:
            result = run_portfolio_dca(market, PortfolioPlan(
                {"QQQ": 1.0}, first, "2025-12-01", monthly_krw=500_000,
                rebalance=mode, monthly_weights=schedule,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            spy, qqq_control = controls["SPY"], controls["QQQ"]
            gates = strict_spy_qqq_gates(result, spy, qqq_control)
            writer.writerow((
                cohort, name, result.xirr, result.vol, result.mdd,
                result.cvar95, len(alarms), result.rebalance_sale_proceeds_krw,
                *gates, all(gates),
            ))
            print(
                f"RESULT {cohort} {name} xirr={result.xirr:.6%} "
                f"vs_qqq={qqq_control.xirr:.6%} vol={result.vol:.6%} "
                f"vs_spy={spy.vol:.6%} mdd={result.mdd:.6%} "
                f"vs_spy={spy.mdd:.6%} cvar={result.cvar95:.6%} "
                f"vs_spy={spy.cvar95:.6%} gates={gates}",
                file=sys.stderr,
            )
    print(
        "RESULT_SCOPE Retrospective 2000 bond payout proxy versus actual 2007 ETF, "
        "500k KRW/month and 0.1% trading/FX on each side; no 2026 forward "
        "or rolling-start validation.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
