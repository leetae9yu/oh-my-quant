"""Historical 2007 ETF-only gate for breadth-warning QQQ/QLD with BIL defense.

Usage: uv run python -m scripts.check_qld_severe
Fixed before this test: buy 70% QQQ / 30% QLD when fewer than 25% of
complete prior-month Nasdaq top-500 stocks lost 10% in 21 days; otherwise
buy BIL only. QLD did not exist for the 2000 cohort, which is NOT tested.
No licensed stock-level or ETF source rows are written to disk.
"""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from omq.data import sources
from omq.data.panel import kst_closes
from omq.data.wrds_conn import connect, query
from omq.engine.portfolio_dca import (
    PortfolioPlan, make_market, run_portfolio_dca, strict_spy_qqq_gates,
)
from omq.strategies.nasdaq_breadth import monthly_nasdaq_breadth, severe_warning
from scripts.check_nasdaq_breadth import SQL
from scripts.run_portfolio_backtests import usdkrw
from scripts.run_taxed_dotcom_benchmarks import actual_price, actual_total, pay_dates, total


def main() -> None:
    """Reconcile the observed leveraged fund and compare identical tax costs."""
    with connect() as db:
        identity = query(db, """
            SELECT DISTINCT permno FROM crsp.stksecurityinfohist
            WHERE ticker = 'QLD'
              AND secinfostartdt <= date '2007-06-01'
              AND secinfoenddt >= date '2007-06-01'
        """)
        if len(identity) != 1:
            raise ValueError(f"Ambiguous 2007 QLD CRSP identity: {len(identity)}")
        permno = int(identity.iloc[0]["permno"])
        daily = sources.crsp_daily(db, (permno,), "2007-06-01", "2025-12-31")
        distributions = sources.crsp_ordinary_distributions(
            db, (permno,), "2007-06-01", "2025-12-31"
        )
        breadth = query(db, SQL)
    rows = daily.set_index("date")
    dates = pd.DatetimeIndex(rows.index)
    wanted = actual_total.loc[
        actual_total.index >= kst_closes(pd.DatetimeIndex(["2007-06-01"]))[0]
    ].index
    if (
        len(wanted.difference(kst_closes(dates)))
        or not dates.is_unique or not dates.is_monotonic_increasing
        or set(rows["ticker"].dropna()) != {"QLD"}
        or rows[["ret", "retx", "prc", "div"]].isna().any().any()
        or (rows["prc"] <= 0).any()
        or (rows[["ret", "retx"]] <= -1).any().any()
        or distributions[["ex_date", "pay_date", "amount"]].isna().any().any()
        or (distributions["pay_date"] < distributions["ex_date"]).any()
        or len(pd.DatetimeIndex(distributions["ex_date"]).difference(dates))
    ):
        raise ValueError("QLD real-ETF price or cash-payments incomplete")
    ordinary = distributions.groupby("ex_date")["amount"].sum().reindex(dates, fill_value=0)
    if not np.allclose(ordinary.to_numpy(), rows["div"].to_numpy(), rtol=1e-5, atol=1e-6):
        raise ValueError("QLD distribution amounts do not reconcile with CRSP daily")
    print(
        f"SOURCE QLD permno={permno} sessions={len(rows)} "
        f"payments={len(distributions)} first={dates[0]:%Y-%m-%d} "
        f"last={dates[-1]:%Y-%m-%d}",
        file=sys.stderr,
    )
    if (
        len(breadth) != 312
        or (breadth["selected"] != 500).any()
        or (breadth["unique_shares"] != 500).any()
        or (breadth["complete"] < 475).any()
    ):
        raise ValueError("Nasdaq top-500 historical source is incomplete")
    print(
        f"SOURCE breadth_months={len(breadth)} "
        f"min_complete={breadth['complete'].min()}",
        file=sys.stderr,
    )
    qld_price = rows["retx"].set_axis(kst_closes(dates)).reindex(actual_price.index)
    qld_total = rows["ret"].set_axis(kst_closes(dates)).reindex(actual_total.index)
    market = make_market(
        actual_price.assign(QLD=qld_price),
        actual_total.assign(QLD=qld_total), usdkrw,
        {**pay_dates, "QLD": distributions[["ex_date", "pay_date"]]},
    )
    severe = breadth.set_index(pd.to_datetime(breadth["session"]).dt.strftime("%Y-%m"))
    months = monthly_nasdaq_breadth(
        total["QQQ"], breadth, "2007-06-01", "2025-12-01",
    )
    schedule: dict[str, dict[str, float]] = {}
    for key in months:
        previous = f"{pd.Timestamp(key) - pd.DateOffset(months=1):%Y-%m}"
        counts = severe.loc[
            [previous], ["severe_losers", "complete"]
        ].to_numpy(dtype=int)[0]
        schedule[key] = (
            {"BIL": 1.0}
            if severe_warning(int(counts[0]), int(counts[1]))
            else {"QQQ": 0.7, "QLD": 0.3}
        )
    plan = PortfolioPlan(
        {"QQQ": 1.0}, "2007-06-01", "2025-12-01",
        monthly_krw=500_000, transaction_cost=0.001, fx_spread=0.001,
    )
    spy = run_portfolio_dca(market, replace(plan, weights={"SPY": 1.0}))
    qqq = run_portfolio_dca(market, plan)
    candidate = run_portfolio_dca(market, replace(
        plan, weights={"QQQ": 0.7, "QLD": 0.3}, monthly_weights=schedule,
    ))
    gates = strict_spy_qqq_gates(candidate, spy, qqq)
    print(
        f"RESULT 2007_actual QQQ70_QLD30_BIL_ALARM "
        f"alarm_months={sum('BIL' in weights for weights in schedule.values())} "
        f"xirr={candidate.xirr:.6%} vs_qqq={qqq.xirr:.6%} "
        f"vol={candidate.vol:.6%} vs_spy={spy.vol:.6%} "
        f"mdd={candidate.mdd:.6%} vs_spy={spy.mdd:.6%} "
        f"cvar={candidate.cvar95:.6%} vs_spy={spy.cvar95:.6%} "
        f"gates={gates} strict={all(gates)}",
        file=sys.stderr,
    )
    print(
        "RESULT_SCOPE Retrospective selection after viewing pre-2026 Nasdaq "
        "history. 2000 is untested because QLD launched later; not a validated "
        "joint-cohort allocation or independent forward result.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
