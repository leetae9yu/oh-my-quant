"""Test one fixed XLK 126-session 20% drawdown guard after KRW costs and tax.

Usage: uv run python -m scripts.check_xlk_drawdown
Both full-cohort gates must pass before any rolling or forward claim.
"""

import csv
import sys

import pandas as pd

from omq.data import sources
from omq.data.panel import kst_closes
from omq.data.wrds_conn import connect
from omq.data.xlk_market import with_observed_xlk
from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.xlk_drawdown import AGGRESSIVE, DEFENSIVE, monthly_xlk_drawdown_weights
from scripts.check_xlk_frontier import XLK_PERMNO
from scripts.run_portfolio_backtests import usdkrw
from scripts.run_taxed_dotcom_benchmarks import (
    actual_price, actual_total, pay_dates, price, total,
)


if __name__ == "__main__":
    db = connect()
    try:
        daily = sources.crsp_daily(db, [XLK_PERMNO], "1999-04-01", "2025-12-31")
        payouts = sources.crsp_ordinary_distributions(
            db, [XLK_PERMNO], "1999-04-01", "2025-12-31"
        )
    finally:
        db.close()
    estimated = with_observed_xlk(price, total, usdkrw, pay_dates, daily, payouts)
    real = with_observed_xlk(actual_price, actual_total, usdkrw, pay_dates, daily, payouts)
    xlk = daily.set_index(kst_closes(pd.DatetimeIndex(daily["date"])))["ret"].reindex(
        estimated.closes
    )
    if xlk.isna().any():
        raise ValueError("XLK drawdown signal has missing daily observations")
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "portfolio", "paid_krw", "terminal_krw", "xirr", "vol",
        "mdd", "cvar95", "peak_kst", "worst_trough_kst",
        "rebalance_sales_krw", "tax_2000_krw", "tax_2022_krw",
        "defensive_months", "return_above_qqq",
        "vol_below_spy", "mdd_below_spy", "cvar95_below_spy", "strict_full_period",
    ))
    for cohort, first, market in (
        ("estimated_after_tax_2000", "2000-01-01", estimated),
        ("actual_etf_2007", "2007-06-01", real),
    ):
        schedule = monthly_xlk_drawdown_weights(xlk, first, "2025-12-01")
        cases = (
            ("SPY100", {"SPY": 1.0}, None),
            ("QQQ100", {"QQQ": 1.0}, None),
            ("XLK_DRAWDOWN", AGGRESSIVE, schedule),
        )
        results = {
            name: run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=monthly,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            for name, weights, monthly in cases
        }
        no_capital_tax = run_portfolio_dca(market, PortfolioPlan(
            AGGRESSIVE, first, "2025-12-01", monthly_krw=500_000,
            rebalance="sell_rebalance", monthly_weights=schedule,
            transaction_cost=0.001, fx_spread=0.001,
            capital_gains_rate=0.0,
        ))
        print(
            f"{cohort} diagnostic only: same policy without capital-gains tax "
            +
            f"MDD={no_capital_tax.mdd:.6f}, with tax MDD={results['XLK_DRAWDOWN'].mdd:.6f}",
            file=sys.stderr,
        )
        spy, qqq = results["SPY100"], results["QQQ100"]
        for name, result in results.items():
            wealth = (1 + result.daily_twr_krw).cumprod()
            trough = (wealth / wealth.cummax() - 1).idxmin()
            peak = wealth.loc[:trough].idxmax()
            gates = (
                result.xirr > qqq.xirr, result.vol < spy.vol,
                result.mdd > spy.mdd, result.cvar95 > spy.cvar95,
            )
            writer.writerow((
                cohort, name, result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95, peak, trough,
                result.rebalance_sale_proceeds_krw,
                result.capital_gains_tax_by_year_krw.get(2000, 0.0),
                result.capital_gains_tax_by_year_krw.get(2022, 0.0),
                sum(weights == DEFENSIVE for weights in schedule.values())
                if name == "XLK_DRAWDOWN" else "",
                *(gate if name == "XLK_DRAWDOWN" else "" for gate in gates),
                all(gates) if name == "XLK_DRAWDOWN" else "",
            ))
