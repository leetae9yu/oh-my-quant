"""Retrospective, predeclared Nasdaq median-minus-QQQ 63-day weakness screen.

Usage: uv run python -m scripts.check_nasdaq_relative_strength
Monthly top-500 membership is as of the previous exchange month close. Only
dated daily CRSP returns through that close enter the 63-session median; no
monthly delisting return or future merger payout enters the warning. Licensed
individual-security rows are not persisted.
"""

import sys

import numpy as np

from omq.data.wrds_conn import connect, query
from omq.strategies.nasdaq_relative_strength import monthly_relative_strength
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
              AND d.dlycaldt >= s.session - interval '105 days'
            ORDER BY d.dlycaldt DESC LIMIT 63
        ) d
    ) recent ON true
), complete AS (
    SELECT session, permno, days = 63 AND observed = 63
        AND oldest >= session - interval '105 days' AS valid,
        exp(gross_log) - 1 AS trailing_return
    FROM histories
)
SELECT session, count(*) AS selected, count(DISTINCT permno) AS unique_shares,
       count(*) FILTER (WHERE valid) AS complete,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY trailing_return)
           FILTER (WHERE valid) AS median_return
FROM complete
GROUP BY session
ORDER BY session
"""


def main() -> None:
    """Apply matured-label Brier screens before contemplating ETF trades."""
    with connect() as db:
        relative = query(db, SQL)
    if len(relative) != 312:
        raise ValueError(f"Expected 312 prior Nasdaq close months, got {len(relative)}")
    print(
        f"SOURCE months={len(relative)} first={relative.iloc[0]['session']} "
        f"last={relative.iloc[-1]['session']} "
        f"min_complete={relative['complete'].min()} "
        f"low_coverage={int((relative['complete'] < 475).sum())}",
        file=sys.stderr,
    )
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        months = monthly_relative_strength(total["QQQ"], relative, first, "2025-12-01")
        keys = list(months)
        for block, start, end in (
            ("development_2016_2020", "2016-01", "2020-12"),
            ("retrospective_2021_2025", "2021-01", "2025-12"),
        ):
            predictions: list[tuple[float, float, float, float, float]] = []
            alarms = 0
            for i, key in enumerate(keys):
                now = months[key]
                if not start <= key <= end or now.loss_event is None:
                    continue
                if now.price_trend is None:
                    continue
                mature = []
                for past in keys[:i]:
                    prior = months[past]
                    if prior.label_end is not None and prior.label_end < now.funding:
                        mature.append(prior)
                if len(mature) < 24:
                    continue
                baseline = (sum(bool(x.loss_event) for x in mature) + 1) / (len(mature) + 2)
                trend_group = [x for x in mature if x.price_trend is now.price_trend]
                trend = (sum(bool(x.loss_event) for x in trend_group) + 1) / (len(trend_group) + 2)
                group = [x for x in mature if x.warning is now.warning]
                standalone = (sum(bool(x.loss_event) for x in group) + 1) / (len(group) + 2)
                intersection = [x for x in group if x.price_trend is now.price_trend]
                combined = (
                    sum(bool(x.loss_event) for x in intersection) + 10 * trend
                ) / (len(intersection) + 10)
                predictions.append((
                    float(now.loss_event), baseline, trend, standalone, combined,
                ))
                alarms += now.warning
            if not predictions:
                raise ValueError(f"No matured {cohort} {block} predictions")
            scored = np.array(predictions)
            brier = np.mean((scored[:, 1:] - scored[:, :1]) ** 2, axis=0)
            print(
                f"RESULT {cohort} {block} "
                f"n={len(scored)} events={int(scored[:, 0].sum())} alarms={alarms} "
                f"frequency={brier[0]:.7f} trend200={brier[1]:.7f} "
                f"relative={brier[2]:.7f} relative_plus_trend={brier[3]:.7f} "
                f"adds_information={brier[2] < min(brier[:2]) and brier[3] < brier[1]}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
