"""Test two historically classified Nasdaq participation warnings.

Usage: uv run python -m scripts.check_nasdaq_breadth
Prior 21 observed daily CRSP total returns of the 500 largest Nasdaq-listed
ordinary shares at each preceding US month close; no CRSP monthly delisting
return (which can include a future payout), current-index membership, or
licensed individual-security rows are stored. Retrospective diagnostic only.
"""

import sys

import numpy as np

from omq.data.wrds_conn import connect, query
from omq.strategies.nasdaq_breadth import monthly_nasdaq_breadth
from scripts.run_taxed_dotcom_benchmarks import total

SQL = """
WITH closes AS (
    SELECT date_trunc('month', dlycaldt)::date AS calendar_month,
           max(dlycaldt)::date AS session
    FROM crsp.dsf_v2
    WHERE permno = 86755
      AND dlycaldt BETWEEN date '1999-12-01' AND date '2025-11-30'
    GROUP BY 1
), ranked AS (
    SELECT c.session, s.permno, row_number() OVER (
        PARTITION BY c.session ORDER BY s.dlycap DESC, s.permno
    ) AS cap_rank
    FROM closes c
    JOIN crsp.dsf_v2 s ON s.dlycaldt = c.session
    JOIN crsp.stksecurityinfohist h
      ON h.permno = s.permno
     AND c.session BETWEEN h.secinfostartdt AND h.secinfoenddt
    WHERE s.primaryexch = 'Q'
      AND h.issuertype = 'CORP'
      AND h.securitytype = 'EQTY'
      AND h.sharetype = 'NS'
      AND s.dlycap > 0
), selected AS (
    SELECT session, permno FROM ranked WHERE cap_rank <= 500
), histories AS (
    SELECT s.session, s.permno, recent.days, recent.observed,
           recent.oldest, recent.gross_log
    FROM selected s
    JOIN LATERAL (
        SELECT count(*) AS days, count(d.dlyret) AS observed,
               min(d.dlycaldt)::date AS oldest,
               sum(ln(greatest(1.0 + d.dlyret, 0.000000000001))) AS gross_log
        FROM (
            SELECT dlycaldt, dlyret FROM crsp.dsf_v2 d
            WHERE d.permno = s.permno
              AND d.dlycaldt <= s.session
              AND d.dlycaldt >= s.session - interval '42 days'
            ORDER BY d.dlycaldt DESC LIMIT 21
        ) d
    ) recent ON true
)
SELECT session, count(*) AS selected, count(DISTINCT permno) AS unique_shares,
       count(*) FILTER (
           WHERE days = 21 AND observed = 21
             AND oldest >= session - interval '42 days'
       ) AS complete,
       count(*) FILTER (
           WHERE days = 21 AND observed = 21 AND gross_log < 0
             AND oldest >= session - interval '42 days'
       ) AS decliners,
       count(*) FILTER (
           WHERE days = 21 AND observed = 21 AND gross_log <= ln(0.9)
             AND oldest >= session - interval '42 days'
       ) AS severe_losers
FROM histories
GROUP BY session
ORDER BY session
"""


def main() -> None:
    """Apply matched matured-label Brier screens before any portfolio trading."""
    with connect() as db:
        breadth = query(db, SQL)
    if len(breadth) != 312:
        raise ValueError(f"Expected 312 prior Nasdaq close months, got {len(breadth)}")
    print(
        f"SOURCE months={len(breadth)} first={breadth.iloc[0]['session']} "
        f"last={breadth.iloc[-1]['session']} "
        f"min_complete={breadth['complete'].min()} "
        f"low_coverage={int((breadth['complete'] < 475).sum())}",
        file=sys.stderr,
    )
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        months = monthly_nasdaq_breadth(total["QQQ"], breadth, first, "2025-12-01")
        keys = list(months)
        for block, start, end in (
            ("development_2016_2020", "2016-01", "2020-12"),
            ("retrospective_2021_2025", "2021-01", "2025-12"),
        ):
            for signal in ("weak_majority", "narrow_leadership"):
                predictions: list[tuple[float, float, float, float, float]] = []
                alarms = 0
                for i, key in enumerate(keys):
                    now = months[key]
                    if not start <= key <= end or now.loss_event is None:
                        continue
                    if now.price_trend is None:
                        continue
                    warning = (
                        now.weak_majority if signal == "weak_majority"
                        else now.narrow_leadership
                    )
                    mature = []
                    for past in keys[:i]:
                        prior = months[past]
                        label_finish = prior.label_end
                        if label_finish is not None and label_finish < now.funding:
                            mature.append(prior)
                    if len(mature) < 24:
                        continue
                    baseline = (sum(bool(x.loss_event) for x in mature) + 1) / (len(mature) + 2)
                    trend_group = [x for x in mature if x.price_trend is now.price_trend]
                    trend = (
                        sum(bool(x.loss_event) for x in trend_group) + 1
                    ) / (len(trend_group) + 2)
                    group = [
                        x for x in mature if (
                            x.weak_majority if signal == "weak_majority"
                            else x.narrow_leadership
                        ) is warning
                    ]
                    standalone = (sum(bool(x.loss_event) for x in group) + 1) / (len(group) + 2)
                    intersection = [x for x in group if x.price_trend is now.price_trend]
                    combined = (
                        sum(bool(x.loss_event) for x in intersection) + 10 * trend
                    ) / (len(intersection) + 10)
                    predictions.append((
                        float(now.loss_event), baseline, trend, standalone, combined,
                    ))
                    alarms += warning
                if not predictions:
                    raise ValueError(f"No matured {cohort} {block} {signal} predictions")
                scored = np.array(predictions)
                brier = np.mean((scored[:, 1:] - scored[:, :1]) ** 2, axis=0)
                print(
                    f"RESULT {cohort} {block} {signal} "
                    f"n={len(scored)} events={int(scored[:, 0].sum())} alarms={alarms} "
                    f"frequency={brier[0]:.7f} trend200={brier[1]:.7f} "
                    f"breadth={brier[2]:.7f} breadth_plus_trend={brier[3]:.7f} "
                    f"adds_information={brier[2] < min(brier[:2]) and brier[3] < brier[1]}",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
