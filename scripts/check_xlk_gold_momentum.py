"""Assess one fixed XLK/gold policy; pre-GLD gold and pre-BIL cash are estimates.

Usage: uv run python -m scripts.check_xlk_gold_momentum
This retrospective screen is not an out-of-sample result.
"""

import csv
import sys

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from omq.data import sources
from omq.data.xlk_market import with_observed_xlk
from omq.data.wrds_conn import connect
from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, PortfolioResult, run_portfolio_dca,
)
from omq.strategies.xlk_gold_momentum import monthly_xlk_gold_momentum
from scripts.run_portfolio_backtests import usdkrw
from scripts.run_taxed_dotcom_benchmarks import (
    actual_price, actual_total, pay_dates, price, total,
)

LAST_MONTH = "2025-12-01"
POLICY = "XLK_GLD_126"
EPISODES = {
    "gfc": ("2007-10-01", "2009-03-31"),
    "covid": ("2020-02-01", "2020-06-30"),
    "rates_2022": ("2022-01-01", "2022-12-31"),
}


def compare(
    market: PortfolioMarket, first: str, last: str,
) -> tuple[dict[str, PortfolioResult], dict[str, dict[str, float]]]:
    """Run the policy and its two identical-cost, identical-tax controls."""
    schedule = monthly_xlk_gold_momentum(market, first, last)
    portfolios = {
        "SPY100": {"SPY": 1.0},
        "QQQ100": {"QQQ": 1.0},
        POLICY: {"XLK": 0.9, "BIL": 0.1},
    }
    results = {
        name: run_portfolio_dca(market, PortfolioPlan(
            weights, first, last, monthly_krw=500_000,
            rebalance="sell_rebalance",
            monthly_weights=schedule if name == POLICY else None,
            transaction_cost=0.001, fx_spread=0.001,
        ))
        for name, weights in portfolios.items()
    }
    return results, schedule


def gates(results: dict[str, PortfolioResult]) -> tuple[bool, bool, bool, bool]:
    """Require each strict after-tax return and KRW risk threshold."""
    policy, spy, qqq = results[POLICY], results["SPY100"], results["QQQ100"]
    return (
        policy.xirr > qqq.xirr,
        policy.vol < spy.vol,
        policy.mdd > spy.mdd,
        policy.cvar95 > spy.cvar95,
    )


def main() -> None:
    """Fetch observed CRSP XLK once and reject on either failed full cohort."""
    db = connect()
    try:
        daily = sources.crsp_daily(db, [86457], "1999-04-01", "2025-12-31")
        payouts = sources.crsp_ordinary_distributions(
            db, [86457], "1999-04-01", "2025-12-31"
        )
    finally:
        db.close()
    cohorts = (
        ("estimated_after_tax_2000", "2000-01-01",
         with_observed_xlk(price, total, usdkrw, pay_dates, daily, payouts)),
        ("actual_etf_2007", "2007-06-01",
         with_observed_xlk(actual_price, actual_total, usdkrw, pay_dates, daily, payouts)),
    )
    print(
        f"observed XLK sessions={len(daily)}; dated ordinary payouts={len(payouts)}; "
        + "2000 GLD/BIL pre-inception estimated",
        file=sys.stderr,
    )
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "window", "portfolio", "paid_krw", "terminal_krw",
        "xirr", "vol", "mdd", "cvar95", "capital_gains_tax_krw",
        "us_withheld_krw", "gld_months", "xlk_months",
        "rebalance_sale_proceeds_krw", "xirr_minus_qqq_pp",
        "vol_minus_spy_pp", "mdd_minus_spy_pp", "cvar95_minus_spy_pp",
        "xirr_gt_qqq", "vol_lt_spy", "mdd_gt_spy", "cvar95_gt_spy", "all_gates",
    ))
    accepted = True
    for cohort, first, market in cohorts:
        results, schedule = compare(market, first, LAST_MONTH)
        checks = gates(results)
        spy, qqq = results["SPY100"], results["QQQ100"]
        gold_months = sum("GLD" in weights for weights in schedule.values())
        for name, result in results.items():
            writer.writerow((
                cohort, "full", name, result.paid_krw, result.terminal_krw,
                result.xirr, result.vol, result.mdd, result.cvar95,
                result.capital_gains_tax_krw, result.us_withheld_krw,
                gold_months if name == POLICY else "",
                len(schedule) - gold_months if name == POLICY else "",
                result.rebalance_sale_proceeds_krw,
                (result.xirr - qqq.xirr) * 100,
                (result.vol - spy.vol) * 100,
                (result.mdd - spy.mdd) * 100,
                (result.cvar95 - spy.cvar95) * 100,
                *(checks if name == POLICY else ("",) * 4),
                all(checks) if name == POLICY else "",
            ))
        accepted &= all(checks)
    if not accepted:
        print("REJECT: at least one full cohort failed; no rolling or stress tests", file=sys.stderr)
        return

    print("Both full cohorts pass; assessing actual-ETF rolling and stress windows", file=sys.stderr)
    actual_market = cohorts[1][2]
    last = pd.Timestamp(LAST_MONTH)
    for years in (10, 15):
        last_start = last - pd.DateOffset(months=12 * years - 1)
        passed = count = 0
        for start in pd.date_range("2007-06-01", last_start, freq="MS"):
            end = start + pd.DateOffset(months=12 * years - 1)
            results, _ = compare(actual_market, str(start.date()), str(end.date()))
            passed += all(gates(results))
            count += 1
        print(f"actual ETF rolling {years}y: {passed}/{count} strict four-gate passes")

    results, _ = compare(actual_market, "2007-06-01", LAST_MONTH)
    for episode, (start, end) in EPISODES.items():
        print(f"actual ETF stress {episode} ({start}..{end}):")
        for name, result in results.items():
            us_days = pd.DatetimeIndex(result.daily_twr_krw.index).tz_convert(
                "America/New_York"
            ).tz_localize(None)
            selected: NDArray[np.float64] = np.asarray(result.daily_twr_krw, dtype=np.float64)[
                (us_days >= pd.Timestamp(start)) & (us_days <= pd.Timestamp(end))
            ]
            wealth: NDArray[np.float64] = np.concatenate((
                np.ones(1, dtype=np.float64), np.cumprod(1 + selected),
            ))
            mdd = float((wealth / np.maximum.accumulate(wealth) - 1).min())
            print(
                f"  {name}: sessions={len(selected)} KRW_TWR={wealth[-1] - 1:.4%} "
                + f"MDD={mdd:.4%} worst_day={np.min(selected):.4%}"
            )


if __name__ == "__main__":
    main()
