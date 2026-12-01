"""Audit and evaluate unchanged failed XLK policies through a complete US month.

Usage: uv run python -m scripts.check_xlk_forward --last-month 2026-08
January-August 2026 is development evidence (XLK was selected after inspecting
other assets in that interval), never an independent out-of-sample result.
"""

import argparse
import csv
from datetime import date
import sys
from typing import cast

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from omq.data import sources
from omq.data.forward_market import require_complete_fx, tail_returns
from omq.data.nasdaq_tail import ETFTail, collect_tail
from omq.data.panel import kst_closes
from omq.data.wrds_conn import connect
from omq.data.xlk_forward import audit_xlk, collect_xlk, require_observed_fx
from omq.data.xlk_market import with_observed_xlk
from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.strategies.xlk_drawdown import monthly_xlk_drawdown_weights
from omq.strategies.xlk_gold_momentum import monthly_xlk_gold_momentum
from scripts.run_portfolio_backtests import distributions, etf_frame, usdkrw
from scripts.run_taxed_dotcom_benchmarks import (
    pay_dates, price, total,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--last-month", default="2026-08")
    args = parser.parse_args()
    last = cast(str, args.last_month)
    end = pd.Timestamp(last + "-01") + pd.offsets.MonthEnd(0)
    if end < pd.Timestamp("2026-01-31"):
        raise ValueError("Forward evaluation must include a complete 2026 month")
    start = date(2025, 12, 1)
    five = collect_tail(start.isoformat(), end.date().isoformat())
    xlk = collect_xlk(start, end.date())
    db = connect()
    try:
        daily = sources.crsp_daily(db, [86457], "1999-04-01", "2025-12-31")
        payouts = sources.crsp_ordinary_distributions(
            db, [86457], "1999-04-01", "2025-12-31"
        )
        raw_fx = sources.compustat_fx(db, ["USD", "KRW"], "2025-12-01")
    finally:
        db.close()
    forward = audit_xlk(xlk, five, daily, payouts, pd.Timestamp("2025-12-31"))
    five_price, five_total, five_pay = tail_returns(five, pd.Timestamp("2025-12-31"))
    combined = ETFTail(
        pd.concat([five.prices, xlk.prices], ignore_index=True),
        pd.concat([five.distributions, xlk.distributions], ignore_index=True),
    )
    current_fx = raw_fx.loc[raw_fx["exrattpd"] == "AR"].pivot(
        index="date", columns="tocurd", values="exratd"
    )[["USD", "KRW"]].dropna()
    if current_fx.empty or (current_fx <= 0).any().any():
        raise ValueError("Missing observed Compustat AR USD/KRW quotes")
    fx_us_dates = pd.DatetimeIndex(current_fx.index)
    last_fx = fx_us_dates[-1]
    require_complete_fx(combined, pd.Timestamp(last + "-01"), fx_us_dates)
    due = combined.distributions.loc[
        (combined.distributions["ex_date"] > pd.Timestamp("2025-12-31")) &
        (combined.distributions["ex_date"] <= end), "pay_date"
    ]
    last_session = cast(pd.Timestamp, five_price.index[-1]).tz_convert(
        "America/New_York"
    ).tz_localize(None).normalize()
    # Every evaluated month is after the US switch to T+1 settlement in 2024.
    settlement = last_session + CustomBusinessDay(calendar=USFederalHolidayCalendar())
    require_observed_fx(fx_us_dates, due, settlement)
    fresh_fx = current_fx["KRW"].div(current_fx["USD"])
    fresh_fx.index = kst_closes(pd.DatetimeIndex(fresh_fx.index))
    fx = pd.concat([usdkrw.loc[usdkrw.index < fresh_fx.index[0]], fresh_fx]).sort_index()
    extended_daily = pd.concat([
        daily, pd.DataFrame({
            "date": pd.DatetimeIndex(forward.price.index).tz_convert("America/New_York")
            .tz_localize(None).normalize(),
            "retx": forward.price.to_numpy(),
            "ret": forward.total.to_numpy(),
        }),
    ], ignore_index=True)
    extended_payouts = pd.concat([payouts, forward.payments], ignore_index=True)
    observed_pay = {
        ticker: pd.concat([
            distributions.loc[
                distributions["permno"] == permno, ["ex_date", "pay_date"]
            ], five_pay[ticker],
        ], ignore_index=True)
        for ticker, permno in (
            ("SPY", 84398), ("QQQ", 86755), ("TLT", 89468),
            ("GLD", 90448), ("BIL", 92027),
        )
    }
    real = with_observed_xlk(
        pd.concat([etf_frame("retx"), five_price]),
        pd.concat([etf_frame("ret"), five_total]),
        fx, observed_pay, extended_daily, extended_payouts,
    )
    estimated = with_observed_xlk(
        pd.concat([price, five_price]), pd.concat([total, five_total]),
        fx, {
            ticker: pd.concat([dates, five_pay[ticker]], ignore_index=True)
            for ticker, dates in pay_dates.items()
        }, extended_daily, extended_payouts,
    )
    print(
        f"as-of KST {pd.Timestamp.now(tz='Asia/Seoul'):%Y-%m-%d %H:%M}; "
        + "CRSP XLK permno 86457 through 2025-12-31, "
        + "Nasdaq post-split non-dividend-adjusted closes and State Street issuer "
        + f"XLSX XLK dated cash 2026-01..{last}; December 2025 CRSP closes "
        + "reconciled with pre-Dec-05 2:1 split normalization, cash reconciled; "
        + f"Compustat AR USD/KRW observed through {last_fx:%Y-%m-%d}; "
        + f"last US session {last_session:%Y-%m-%d}, settlement {settlement:%Y-%m-%d}",
        file=sys.stderr,
    )
    print(
        "2026 Jan-Aug is development evidence selected after other assets were inspected; "
        + "historical XLK policies FAILED; October-and-later unseen observations only "
        + "are prospective. Closes/FX are execution-price approximations, not fills.",
        file=sys.stderr,
    )
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "window", "policy", "paid_krw", "terminal_krw",
        "after_tax_xirr", "vol", "mdd", "cvar95", "us_withheld_krw",
        "capital_gains_tax_krw", "xirr_gt_qqq", "vol_lt_spy",
        "mdd_gt_spy", "cvar95_gt_spy", "all_gates",
    ))
    for cohort, first, market in (
        ("estimated_2000", "2000-01-01", estimated),
        ("actual_etf_2007", "2007-06-01", real),
    ):
        xlk_returns = pd.Series(
            market.price[:, market.tickers.index("XLK")],
            index=market.closes,
        ).pct_change()
        # Total-return signal: price return plus ex-date distribution yield.
        xlk_returns = xlk_returns.add(
            market.dividend[:, market.tickers.index("XLK")], fill_value=0.0
        ).fillna(0.0)
        schedules = {
            "XLK_DRAWDOWN_126_20": monthly_xlk_drawdown_weights(
                xlk_returns, first, last + "-01"
            ),
            "XLK_GLD_MOMENTUM_126": monthly_xlk_gold_momentum(
                market, first, last + "-01"
            ),
        }
        policies = {
            "SPY100": ({"SPY": 1.0}, None),
            "QQQ100": ({"QQQ": 1.0}, None),
            "XLK100": ({"XLK": 1.0}, None),
            "XLK70_GLD30": ({"XLK": 0.7, "GLD": 0.3}, None),
            "XLK_DRAWDOWN_126_20": ({"XLK": 1.0}, schedules["XLK_DRAWDOWN_126_20"]),
            "XLK_GLD_MOMENTUM_126": (
                {"XLK": 0.9, "BIL": 0.1}, schedules["XLK_GLD_MOMENTUM_126"]
            ),
        }
        results = {
            name: run_portfolio_dca(market, PortfolioPlan(
                weights, first, last + "-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=schedule,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            for name, (weights, schedule) in policies.items()
        }
        spy, qqq = results["SPY100"], results["QQQ100"]
        for name, result in results.items():
            gates = (
                result.xirr > qqq.xirr, result.vol < spy.vol,
                result.mdd > spy.mdd, result.cvar95 > spy.cvar95,
            )
            writer.writerow((
                cohort, "development_2026_Jan_Aug" if last == "2026-08"
                else "historical_inspected_not_independent",
                name, result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95, result.us_withheld_krw,
                result.capital_gains_tax_krw,
                *(gates if name not in ("SPY100", "QQQ100") else ("",) * 4),
                all(gates) if name not in ("SPY100", "QQQ100") else "",
            ))


if __name__ == "__main__":
    main()
