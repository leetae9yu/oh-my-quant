"""Historical raw monthly return screen, not a DCA, execution, or tax backtest.

Run with:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
 taskset -c 0-1 prlimit --as=2684354560 -- uv run python -m scripts.check_stock_selection
"""

from __future__ import annotations

from collections import defaultdict
from calendar import monthrange
from datetime import date, timedelta
from time import monotonic

from omq.data.wrds_conn import connect, query
from omq.strategies.stock_selection import (
    MonthScore,
    StockMonth,
    annualized,
    mature_training,
    score_month,
    sic_concentration,
)
from sklearn.ensemble import HistGradientBoostingRegressor

# Rank securities on the completed PRIOR month, using as-of ordinary-share
# classifications at that date. The following month's return is LEFT joined,
# never an inner-join condition for inclusion. No S&P 500 membership is used.
SQL = """
WITH ranked AS (
    SELECT s.mthcaldt AS known_close, s.permno, s.mthcap,
           h.siccd,
           row_number() OVER (
               PARTITION BY s.mthcaldt ORDER BY s.mthcap DESC, s.permno
           ) AS cap_rank
    FROM crsp.msf_v2 s
    JOIN crsp.stksecurityinfohist h
      ON h.permno = s.permno
     AND h.secinfostartdt <= s.mthcaldt
     AND h.secinfoenddt >= s.mthcaldt
     AND h.issuertype = 'CORP'
     AND h.securitytype = 'EQTY'
     AND h.sharetype = 'NS'
    WHERE s.mthcaldt BETWEEN date '1994-12-01' AND date '2025-11-30'
      AND s.mthcap > 0
), chosen AS (
    SELECT * FROM ranked WHERE cap_rank <= 500
)
SELECT (date_trunc('month', c.known_close) + interval '2 months - 1 day')::date
           AS month,
       c.known_close,
       c.permno, c.mthcap::double precision AS cap,
       CASE WHEN hist.momentum_count = 11
            THEN exp(hist.momentum_log)::double precision - 1
       END AS momentum,
       CASE WHEN hist.vol_count = 6 THEN hist.volatility::double precision
       END AS volatility,
       n.mthret::double precision AS forward_return,
       n.mthretflg AS return_flag, n.mthdelflg AS delist_flag,
       c.siccd::text AS sic
FROM chosen c
LEFT JOIN LATERAL (
    SELECT count(*) FILTER (
               WHERE t.mthcaldt < date_trunc('month', c.known_close)
                 AND t.mthret IS NOT NULL
           ) AS momentum_count,
           sum(ln(greatest(1.0 + t.mthret, 0.000000000001))) FILTER (
               WHERE t.mthcaldt < date_trunc('month', c.known_close)
           ) AS momentum_log,
           count(*) FILTER (
               WHERE t.mthcaldt >= date_trunc('month', c.known_close) - interval '5 months'
                 AND t.mthret IS NOT NULL
           ) AS vol_count,
           stddev_pop(t.mthret) FILTER (
               WHERE t.mthcaldt >= date_trunc('month', c.known_close) - interval '5 months'
           ) AS volatility
    FROM crsp.msf_v2 t
    WHERE t.permno = c.permno
      AND t.mthcaldt >= date_trunc('month', c.known_close) - interval '11 months'
      AND t.mthcaldt <= c.known_close
) hist ON true
LEFT JOIN crsp.msf_v2 n
  ON n.permno = c.permno
 AND n.mthcaldt >= date_trunc('month', c.known_close) + interval '1 month'
 AND n.mthcaldt < date_trunc('month', c.known_close) + interval '2 months'
ORDER BY month, c.mthcap DESC, c.permno
"""
QQQ_SQL = """
SELECT mthcaldt AS month, mthret::double precision AS ret, mthretflg
FROM crsp.msf_v2 WHERE permno = 86755
  AND mthcaldt BETWEEN date '2000-01-01' AND date '2025-12-31'
ORDER BY mthcaldt
"""
PERIODS = (
    ("dotcom", date(2000, 1, 1), date(2006, 12, 31)),
    ("validation", date(2007, 6, 1), date(2015, 12, 31)),
    ("later", date(2016, 1, 1), date(2025, 12, 31)),
    ("sealed_2021_25", date(2021, 1, 1), date(2025, 12, 31)),
    ("post_2007", date(2007, 6, 1), date(2025, 12, 31)),
)


def main() -> None:
    started = monotonic()
    with connect() as db:
        frame = query(db, SQL)
        qqq_frame = query(db, QQQ_SQL)
    rows: dict[date, list[StockMonth]] = defaultdict(list)
    for month, known_close, permno, cap, mom, vol, ret, flag, dflag, sic in frame.itertuples(
        index=False, name=None
    ):
        rows[month].append(StockMonth(
            month, known_close, int(permno), float(cap),
            float(mom) if mom is not None and mom == mom else None,
            float(vol) if vol is not None and vol == vol else None,
            float(ret) if ret is not None and ret == ret else None,
            flag if isinstance(flag, str) else None,
            dflag if isinstance(dflag, str) else None,
            sic if isinstance(sic, str) else None,
        ))
    del frame
    qqq = {date(month.year, month.month, monthrange(month.year, month.month)[1]): float(ret)
           for month, ret, _ in qqq_frame.itertuples(index=False, name=None)
           if ret is not None and ret == ret}
    del qqq_frame
    months = sorted(rows)
    if months[0] != date(1995, 1, 31) or months[-1] != date(2025, 12, 31):
        raise ValueError(f"Unexpected CRSP coverage {months[0]}..{months[-1]}")
    # Common shares have a -100% gross-return floor, even when a merger's
    # successor valuation is unavailable. Report the bounds, not observed P&L.
    for month in months:
        selected = rows[month]
        if len(selected) != 500:
            raise ValueError(f"{month}: selected={len(selected)} instead of 500")
    print(
        f"CRSP 1995-01..2025-12: {len(months)} cohorts, "
        f"{sum(map(len, rows.values()))} selected stock-months; "
        f"floor_bound_outcomes={sum(r.forward_return is None or r.delist_flag in ('G', 'M') for group in rows.values() for r in group)}; "
        f"DE outcomes={sum(r.return_flag == 'DE' for group in rows.values() for r in group)}; "
        f"query_seconds={monotonic() - started:.1f}"
    )
    scores: list[MonthScore] = []
    model: HistGradientBoostingRegressor | None = None
    all_rows = [r for month in months for r in rows[month]]
    for month in months:
        if month.year < 2000:
            continue
        if month.month == 1:
            x, y = mature_training(
                all_rows, date(month.year, 1, 1), floor_missing=True,
            )
            model = HistGradientBoostingRegressor(
                max_iter=60, max_leaf_nodes=15, min_samples_leaf=100,
                l2_regularization=0.1, random_state=0,
            ).fit(x, y)
        previous_close = month.replace(day=1) - timedelta(days=1)
        scores.append(score_month(
            previous_close, rows[month], model, floor_missing=True,
        ))
    for name, first, last in PERIODS:
        subset = [s for s in scores if first <= s.month <= last]
        bench = annualized([s.benchmark for s in subset])
        qret = [qqq[s.month] for s in subset]
        if len(qret) != len(subset):
            raise ValueError(f"{name}: missing QQQ monthly observations")
        qann = annualized(qret)
        print(
            f"{name} {subset[0].month}..{subset[-1].month} n={len(subset)} "
            f"top500_lower_bound={bench:.4%} QQQ={qann:.4%} "
            f"floor_bound_cohort_rows={sum(s.bounded_cohort for s in subset)}"
        )
        for s in subset:
            if s.model is None or s.model_hits is None or s.model_sics is None:
                raise ValueError(f"Missing model score for {s.month}")
        cases = (
            ("A_momentum", [s.momentum for s in subset],
             [s.momentum_hits for s in subset], [s.momentum_sics for s in subset]),
            ("B_HGB", [s.model for s in subset if s.model is not None],
             [s.model_hits for s in subset if s.model_hits is not None],
             [s.model_sics for s in subset if s.model_sics is not None]),
        )
        for label, values, hits, sectors in cases:
            result = annualized(values)
            sic, share = sic_concentration(sectors)
            print(
                f"  {label}: gross_usd_lower_bound_cagr={result:.4%} "
                f"excess_top500_lower_bound={result - bench:+.4%} "
                f"excess_QQQ={result - qann:+.4%} "
                f"floor_bound_selected={sum(s.bounded_momentum if label == 'A_momentum' else s.bounded_model or 0 for s in subset)} "
                f"stock_hits_above_monthly_top500={sum(hits)}/{len(subset)*10} "
                f"top_SIC2={sic}:{share:.1%}"
            )
    for label in ("momentum", "model"):
        early = [s for s in scores if 2000 <= s.month.year <= 2006]
        later = [
            s for s in scores if date(2007, 6, 1) <= s.month <= date(2025, 12, 31)
        ]
        passed = all(
            annualized([
                s.momentum for s in group
            ] if label == "momentum" else [
                s.model for s in group if s.model is not None
            ]) >
            max(
                annualized([s.benchmark for s in group]),
                annualized([qqq[s.month] for s in group]),
            )
            for group in (early, later)
        )
        print(
            f"raw_usd_cagr_screen_{label}="
            f"{'ABOVE_BOTH_BENCHMARKS' if passed else 'NOT_ABOVE_BOTH'}"
        )
    print(
        "Scope: worst-case -100% for any missing/merger-payout-excluded common share; "
        "historical USD return lower bound, NOT observed or investable P&L. "
        "Raw CAGR is not a necessary condition for monthly DCA XIRR. "
        "SIC2 is not a sector taxonomy. "
        "No sell proceeds, bid/ask spread, corporate-action exercise, daily KRW risk, "
        "tax, rolling, or truly prospective performance is inferred."
    )


if __name__ == "__main__":
    main()
