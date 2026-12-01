"""Screen FY1 EPS revision breadth with a same-fiscal-year FY2 rollover bridge.

Usage: uv run python -m scripts.check_eps_rollover_breadth
This is a historical prediction screen, not a costed or forward-validated portfolio.
Licensed I/B/E/S and CRSP rows remain on WRDS; only monthly aggregates are returned.
"""

from __future__ import annotations

import csv
import sys
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo

import numpy as np

from omq.data.wrds_conn import connect, query
from scripts.run_taxed_dotcom_benchmarks import total

SQL = """
WITH ranked AS (
 SELECT s.mthcaldt known_close,s.permno,s.mthcap,s.mthprc,
  row_number() over(partition by s.mthcaldt order by s.mthcap desc,s.permno) cap_rank
 FROM crsp.msf_v2 s JOIN crsp.stksecurityinfohist h
  ON h.permno=s.permno AND h.secinfostartdt<=s.mthcaldt AND h.secinfoenddt>=s.mthcaldt
  AND h.issuertype='CORP' AND h.securitytype='EQTY' AND h.sharetype='NS'
 WHERE s.mthcaldt between date '2010-12-01' and date '2025-11-30'
 AND s.mthcap>0
), chosen AS (SELECT * FROM ranked WHERE cap_rank<=500),
scores AS (
 SELECT (date_trunc('month',c.known_close)+interval '2 months - 1 day')::date AS month_date,
 CASE WHEN cur.medest IS NOT NULL AND old.medest IS NOT NULL AND c.mthprc>0
  THEN (cur.medest-old.medest)/greatest(c.mthprc,1.0) END revision,
 old.fpi old_fpi
 FROM chosen c
 LEFT JOIN LATERAL (
  SELECT ticker,sdate FROM wrdsapps_link_crsp_ibes.ibcrsphist l
  WHERE l.permno=c.permno AND l.sdate<=(date_trunc('month',c.known_close)+interval '1 month')::date
   AND coalesce(l.edate,date '9999-12-31')>=(date_trunc('month',c.known_close)+interval '1 month')::date
   AND l.score<=1 ORDER BY l.score,l.sdate desc,l.ticker limit 1
 ) l ON true
 LEFT JOIN LATERAL (
  SELECT s.statpers,s.medest,s.numest,s.fpedats FROM ibes.statsum_epsus s
  WHERE s.ticker=l.ticker AND s.measure='EPS' AND s.fpi='1' AND s.estflag='P'
   AND s.curcode='USD' AND s.numest>=3 AND s.medest is not null
   AND s.statpers>=l.sdate
   AND s.statpers<(date_trunc('month',c.known_close)+interval '1 month')::date
   AND s.statpers>=(date_trunc('month',c.known_close)+interval '1 month')::date-interval '45 days'
  ORDER BY s.statpers desc,s.numest desc,s.fpedats,s.medest desc limit 1
 ) cur ON true
 LEFT JOIN LATERAL (
  SELECT x.statpers,x.medest,x.fpi FROM ibes.statsum_epsus x
  WHERE x.ticker=l.ticker AND x.measure='EPS' AND x.fpi IN ('1','2') AND x.estflag='P'
   AND x.curcode='USD' AND x.fpedats=cur.fpedats AND x.numest>=3 AND x.medest is not null
   AND x.statpers>=l.sdate AND x.statpers<=cur.statpers-interval '60 days'
  ORDER BY (x.fpi<>'1'),x.statpers desc,x.numest desc,x.medest desc limit 1
 ) old ON true
)
SELECT month_date,count(*) total,count(revision) matched,
 count(revision) FILTER(WHERE old_fpi='2') fy2_bridge,
 (count(*) FILTER (WHERE revision>0))::double precision/nullif(count(revision),0) positive_breadth
FROM scores GROUP BY month_date ORDER BY month_date
"""

KST = ZoneInfo("Asia/Seoul")
BLOCKS = (("2016_2020", "2016-01", "2020-12"),
          ("2021_2025", "2021-01", "2025-09"))


def main() -> None:
    """Compare lagged EPS-breadth alarms with matched past-only crash baselines."""
    with connect() as db:
        frame = query(db, SQL)
    closes = total.index
    nav = np.cumprod(1 + total.QQQ.to_numpy(dtype=float))
    months: list[str] = []
    fundings: list[datetime] = []
    breadth: list[float] = []
    trend: list[bool] = []
    events: list[bool | None] = []
    ends: list[datetime | None] = []
    matches: list[int] = []
    bridges: list[int] = []
    for row in frame.itertuples(index=False):
        month = datetime.strptime(str(row.month_date)[:10], "%Y-%m-%d").date()
        first = month.replace(day=1)
        first += timedelta(days=max(0, 7 - first.weekday()) if first.weekday() >= 5 else 0)
        funding = datetime.combine(first, time(9), tzinfo=KST)
        pos = int(closes.searchsorted(funding, side="left")) - 1
        assert pos >= 200 and closes[pos] < funding
        assert int(str(row.total)) == 500 and int(str(row.matched)) >= 200
        assert row.positive_breadth is not None
        months.append(f"{month:%Y-%m}")
        fundings.append(funding)
        breadth.append(float(str(row.positive_breadth)))
        trend.append(bool(nav[pos] < np.mean(nav[pos - 199:pos + 1])))
        matches.append(int(str(row.matched)))
        bridges.append(int(str(row.fy2_bridge)))
        if pos + 63 >= len(closes):
            events.append(None)
            ends.append(None)
            continue
        path = np.r_[1.0, nav[pos + 1:pos + 64] / nav[pos]]
        events.append(bool(np.min(path / np.maximum.accumulate(path) - 1) <= -0.15))
        ends.append(closes[pos + 63])
    assert len(months) == 180 and months[0] == "2011-01" and months[-1] == "2025-12"
    flags: list[bool | None] = [None] * len(months)
    for i in range(36, len(months)):
        flags[i] = bool(breadth[i] < np.quantile(breadth[i - 36:i], 0.2))

    writer = csv.writer(sys.stdout)
    writer.writerow(("block", "decisions", "events", "alarms", "alarmed_events",
                     "frequency_brier", "trend_brier", "breadth_brier",
                     "breadth_given_trend_brier"))
    print(
        f"COVERAGE months={len(months)} min_matched={min(matches)} "
        f"bridged_fy2_stock_months={sum(bridges)}",
        file=sys.stderr,
    )
    for block, start, stop in BLOCKS:
        scores: list[tuple[float, float, float, float, float]] = []
        alarm_count = 0
        alarm_events = 0
        for i, month in enumerate(months):
            if not (start <= month <= stop and flags[i] is not None and events[i] is not None):
                continue
            history = [
                j for j in range(36, i)
                if flags[j] is not None and (end := ends[j]) is not None and end < fundings[i]
            ]
            if len(history) < 24:
                continue
            base = (1 + sum(bool(events[j]) for j in history)) / (len(history) + 2)
            like_trend = [j for j in history if trend[j] == trend[i]]
            trend_p = (sum(bool(events[j]) for j in like_trend) + 10 * base) / (len(like_trend) + 10)
            like_breadth = [j for j in history if flags[j] == flags[i]]
            breadth_p = (
                sum(bool(events[j]) for j in like_breadth) + 10 * base
            ) / (len(like_breadth) + 10)
            joint = [j for j in like_trend if flags[j] == flags[i]]
            joint_p = (sum(bool(events[j]) for j in joint) + 10 * trend_p) / (len(joint) + 10)
            actual = float(bool(events[i]))
            scores.append((actual, base, trend_p, breadth_p, joint_p))
            alarm_count += bool(flags[i])
            alarm_events += bool(flags[i]) and bool(events[i])
        values = np.asarray(scores, dtype=float)
        assert len(values) >= 50 and np.isfinite(values).all()
        writer.writerow((
            block, len(values), int(values[:, 0].sum()), alarm_count, alarm_events,
            *(f"{np.mean((values[:, column] - values[:, 0]) ** 2):.8f}" for column in range(1, 5)),
        ))
    for anchor in ("2020-02", "2020-03", "2021-12", "2022-01"):
        i = months.index(anchor)
        print(
            f"ANCHOR {anchor} coverage={matches[i]} fy2_bridge={bridges[i]} "
            f"breadth={breadth[i]:.5f} flag={flags[i]} event={events[i]}",
            file=sys.stderr,
        )
    print(
        "HISTORICAL SCREEN ONLY: FY1 revision prefers a 60-day-prior same-year FY1, "
        "else FY2, with no future fiscal-year or funding data; 2019-2025 was already "
        "seen in research. Labels are overlapping 63-session QQQ drawdowns. "
        "No KRW DCA, taxes, trading costs, or independent vintage check.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
