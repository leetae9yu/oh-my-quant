"""Read-only CRSP gross daily KRW risk screen for the as-of momentum top ten.

Run with:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
 taskset -c 0-1 prlimit --as=2684354560 -- uv run python -m scripts.check_stock_daily_risk

The 2000-01 cohort is a proxy for ETF availability, not a proxy for stock
returns: all selected common shares and SPY have observed CRSP daily returns.
No licensed row-level data are written. Gross TWR is not taxable DCA XIRR.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from omq.data.panel import usdkrw
from omq.data.wrds_conn import connect, query
from omq.strategies.stock_daily_risk import (
    DailyStock, DelistingAction, IncompleteDailyData, krw_returns, leaders,
    parse_actions, risk, stock_path,
)
from omq.strategies.stock_selection import StockMonth
from scripts.check_stock_selection import SQL as MONTHLY_SQL

LAST = date(2025, 12, 31)
FIRST = date(2000, 1, 1)
ACTUAL = date(2007, 6, 1)
SPY = 84398
STRESS = (
    ("dotcom", date(2000, 3, 1), date(2002, 10, 31)),
    ("gfc", date(2007, 10, 1), date(2009, 3, 31)),
    ("covid", date(2020, 2, 1), date(2020, 6, 30)),
    ("rates_2022", date(2022, 1, 1), date(2022, 12, 31)),
)


def _float(value: float | None) -> float | None:
    return float(value) if value is not None and pd.notna(value) else None


def _daily(value: tuple[float | None, float | None, float | None, str | None, str | None, str | None]) -> DailyStock:
    ret, price, previous, missing, delist, distribution = value
    return DailyStock(
        _float(ret), _float(price), _float(previous),
        missing, delist, distribution,
    )


def _selection(
    frame: pd.DataFrame, count: int,
) -> dict[tuple[int, int], tuple[StockMonth, ...]]:
    groups: dict[tuple[int, int], list[StockMonth]] = defaultdict(list)
    for month, known, permno, cap, mom, vol, ret, flag, dflag, sic in frame.itertuples(index=False, name=None):
        if not FIRST <= month <= LAST:
            continue
        groups[(month.year, month.month)].append(StockMonth(
            month, known, int(permno), float(cap), _float(mom), _float(vol),
            _float(ret),
            flag if isinstance(flag, str) else None,
            dflag if isinstance(dflag, str) else None,
            sic if isinstance(sic, str) else None,
        ))
    months = [(year, month) for year in range(2000, 2026) for month in range(1, 13)]
    if set(groups) != set(months):
        raise IncompleteDailyData(
            f"Expected all 312 monthly cap cohorts; missing={sorted(set(months) - set(groups))}"
        )
    return {month: leaders(groups[month], count) for month in months}


def _stock_query(selected: dict[tuple[int, int], tuple[StockMonth, ...]]) -> str:
    values = ",".join(
        f"(make_date({year},{month},1),{row.permno})"
        for (year, month), rows in selected.items() for row in rows
    )
    return f"""
WITH chosen(month, permno) AS (VALUES {values})
SELECT c.permno, d.dlycaldt, d.dlyret, d.dlyprc, d.dlyprevprc,
       d.dlyretmissflg, d.dlydelflg, d.dlydistretflg
FROM chosen c
LEFT JOIN crsp.dsf_v2 d
  ON d.permno = c.permno
 AND d.dlycaldt >= c.month
 AND d.dlycaldt < c.month + interval '1 month'
ORDER BY c.permno, d.dlycaldt
"""


def _action_query(events: list[tuple[date, int]]) -> str:
    values = ",".join(f"(date '{day.isoformat()}', {permno})" for day, permno in events)
    return f"""
WITH event(day, permno) AS (VALUES {values})
SELECT e.day, e.permno, x.delpaymenttype, x.deldivamt,
       z.distype, z.disdivamt, z.dispermno
FROM event e
LEFT JOIN LATERAL (
    SELECT delpaymenttype, deldivamt
    FROM crsp.stkdelists s
    WHERE s.permno = e.permno
      AND s.delistingdt BETWEEN e.day - interval '10 days' AND e.day + interval '2 days'
    ORDER BY abs(s.delistingdt - e.day), s.delistingdt DESC
    LIMIT 1
) x ON true
LEFT JOIN crsp.stkdistributions z
  ON z.permno = e.permno
 AND z.disexdt BETWEEN e.day AND e.day + interval '1 day'
ORDER BY e.day, e.permno, z.disseqnbr
"""


def _successor_query(actions: dict[tuple[date, int], DelistingAction]) -> str:
    pairs = sorted({
        (day.replace(day=1), successor)
        for (day, _), action in actions.items()
        for successor, _ in action.successors
    })
    values = ",".join(
        f"(date '{month.isoformat()}', {permno})" for month, permno in pairs
    )
    return f"""
WITH chosen(month, permno) AS (VALUES {values})
SELECT c.permno, d.dlycaldt, d.dlyret, d.dlyprc, d.dlyprevprc,
       d.dlyretmissflg, d.dlydelflg, d.dlydistretflg
FROM chosen c
LEFT JOIN crsp.dsf_v2 d
  ON d.permno = c.permno
 AND d.dlycaldt >= c.month
 AND d.dlycaldt < c.month + interval '1 month'
ORDER BY c.permno, d.dlycaldt
"""


def _observations(frame: pd.DataFrame) -> dict[tuple[date, int], DailyStock]:
    result: dict[tuple[date, int], DailyStock] = {}
    for permno, day, ret, price, previous, missing, delist, distribution in frame.itertuples(index=False, name=None):
        if day is None:
            continue
        key = (day, int(permno))
        if key in result:
            raise IncompleteDailyData(f"{day}: duplicate CRSP daily permno={permno}")
        result[key] = _daily((ret, price, previous, missing, delist, distribution))
    return result


def _spy_query() -> str:
    return f"""
SELECT permno, dlycaldt, dlyret, dlyprc, dlyprevprc,
       dlyretmissflg, dlydelflg, dlydistretflg
FROM crsp.dsf_v2 WHERE permno={SPY}
  AND dlycaldt BETWEEN make_date(1999,12,1) AND make_date(2025,12,31)
ORDER BY dlycaldt
"""


def _report(label: str, stock: dict[date, float], spy: dict[date, float]) -> None:
    left, right = risk(stock), risk(spy)
    verdict = (
        "PASS_GROSS_RISK_ONLY"
        if left.vol < right.vol and left.mdd > right.mdd and left.cvar95 > right.cvar95
        else "REJECT_GROSS_RISK"
    )
    print(
        f"{label}: identical_US_sessions={len(stock)} "
        f"stock vol={left.vol:.6%} MDD={left.mdd:.6%} CVaR95={left.cvar95:.6%} "
        f"peak={left.peak} trough={left.trough} terminal_gross={left.terminal:.6f}; "
        f"SPY vol={right.vol:.6%} MDD={right.mdd:.6%} CVaR95={right.cvar95:.6%} "
        f"peak={right.peak} trough={right.trough} terminal_gross={right.terminal:.6f}; "
        f"verdict={verdict}", flush=True,
    )
    for name, start, end in STRESS:
        in_window = {day: value for day, value in stock.items() if start <= day <= end}
        if not in_window:
            continue
        control = {day: spy[day] for day in in_window}
        a, b = risk(in_window), risk(control)
        print(
            f"  {name} {start}..{end}: sessions={len(in_window)} "
            f"stock gross={a.terminal - 1:.6%} MDD={a.mdd:.6%} CVaR95={a.cvar95:.6%}; "
            f"SPY gross={b.terminal - 1:.6%} MDD={b.mdd:.6%} CVaR95={b.cvar95:.6%}",
            flush=True,
        )


def main(count: int = 10) -> None:
    """Query only existing data and fail closed on missing market sessions."""
    if count not in (10, 20):
        raise ValueError(f"Only predeclared top-10 and top-20 baskets are supported: {count}")
    with connect() as db:
        monthly = query(db, MONTHLY_SQL)
        selected = _selection(monthly, count)
        del monthly
        daily = query(db, _stock_query(selected))
        spy_frame = query(db, _spy_query())
        events = [
            (day, int(permno))
            for permno, day, _, _, _, _, delist, _ in daily.itertuples(index=False, name=None)
            if day is not None and delist == "Y"
            and int(permno) in {row.permno for row in selected[(day.year, day.month)]}
        ]
        action_frame = query(db, _action_query(events))
        actions = parse_actions(action_frame.itertuples(index=False, name=None))
        successors = query(db, _successor_query(actions))
    observations = _observations(daily)
    del daily
    for key, row in _observations(successors).items():
        if key in observations and observations[key] != row:
            raise IncompleteDailyData(f"{key}: conflicting selected and successor observations")
        observations[key] = row
    del successors
    spy_rows = _observations(spy_frame)
    del spy_frame
    all_days = sorted(day for day, permno in spy_rows if permno == SPY)
    days = [day for day in all_days if FIRST <= day <= LAST]
    if not days or days[-1] != LAST:
        raise IncompleteDailyData("SPY December 2025 session coverage incomplete")
    spy: dict[date, float] = {}
    for day in days:
        row = spy_rows[(day, SPY)]
        if (
            row.ret is None or not np.isfinite(row.ret) or row.ret < -1
            or row.missing_flag not in (None, "NA") or row.delist_flag in ("G", "M")
        ):
            raise IncompleteDailyData(f"{day}: missing SPY benchmark return")
        spy[day] = row.ret
    del spy_rows
    raw_fx = pd.read_parquet(
        Path(__file__).resolve().parents[1] / "data/raw/fx_gbp_daily.parquet",
        columns=["date", "tocurd", "exrattpd", "exratd"],
    )
    fx_series = usdkrw(raw_fx, pd.DatetimeIndex(sorted(raw_fx["date"].unique())))
    fx = {
        day: float(rate)
        for day, rate in zip(
            pd.DatetimeIndex(fx_series.index).date, fx_series.to_numpy(), strict=True,
        )
        if pd.notna(rate)
    }
    del raw_fx, fx_series
    print(
        f"missing_session_check: SPY={len(days)} selected_months={len(selected)} "
        f"selected_daily_rows={len(observations)} FX_quotes={len(fx)} "
        f"delisting_events={len(events)} settled_actions={len(actions)} "
        f"selected holdings require {count} returns on every US session",
        flush=True,
    )
    failures: list[str] = []
    july_days = [day for day in days if (day.year, day.month) == (2014, 7)]
    try:
        july_path = stock_path(
            {(2014, 7): selected[(2014, 7)]}, july_days, observations, actions,
        )
        july_return = float(np.prod(1 + np.array(list(july_path.values()))) - 1)
        if len(july_days) != 22 or (
            count == 10 and abs(july_return - (-0.0290819)) > 0.0002
        ):
            raise IncompleteDailyData(
                f"July 2014 FRX/ACT stock aggregate {july_return:.8f} "
                "disagrees with observed -0.0290819 or 22 US sessions"
            )
        print(
            f"FRX July 2014: stock/cash ACT successor, {len(july_days)} US sessions, "
            f"top{count} gross USD={july_return:.7%}; CRSP FRX monthly return absent",
            flush=True,
        )
    except IncompleteDailyData as error:
        failures.append(f"July 2014 action check: {error}")
        print(f"July 2014 action check: INCOMPLETE {error}", flush=True)
    for label, first in (("2000-01_proxy", FIRST), ("2007-06_actual_ETF", ACTUAL)):
        cohort_days = [day for day in days if day >= first]
        anchor = all_days[all_days.index(cohort_days[0]) - 1]
        try:
            gross = stock_path(selected, cohort_days, observations, actions)
            if len(gross) != len(cohort_days):
                raise IncompleteDailyData(f"{label}: missing selected US session")
            krw_stock, krw_spy = krw_returns(
                gross, {day: spy[day] for day in cohort_days}, fx, anchor,
            )
            _report(f"{label}_top{count}", krw_stock, krw_spy)
        except IncompleteDailyData as error:
            failures.append(f"{label}: {error}")
            print(f"{label}: INCOMPLETE {error}", flush=True)
    if failures:
        raise IncompleteDailyData("; ".join(failures))
    print(
        "Gross observed CRSP total returns and one-session-lagged observed USDKRW; "
        "monthly as-of cap/momentum selections. No transaction costs, execution, "
        "dividend tax, realized gains, DCA contributions, or XIRR inference.",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise ValueError("At most one top-N argument is accepted")
    main(int(sys.argv[1]) if len(sys.argv) == 2 else 10)
