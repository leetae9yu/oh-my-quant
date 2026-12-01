"""Retrospective Nasdaq top-ten market-cap crowding diagnostic.

Usage: uv run python -m scripts.check_nasdaq_concentration
Only prior-close as-of Nasdaq ordinary shares and prior twelve-month cap
shares; never backfill current Nasdaq-100 membership or save licensed rows.
"""

import sys

import numpy as np

from omq.data.wrds_conn import connect, query
from omq.strategies.nasdaq_concentration import monthly_concentration
from scripts.run_taxed_dotcom_benchmarks import total

SQL = """
WITH closes AS (
    SELECT date_trunc('month', dlycaldt)::date AS calendar_month,
           max(dlycaldt)::date AS session
    FROM crsp.dsf_v2
    WHERE permno = 84398
      AND dlycaldt BETWEEN date '1998-12-01' AND date '2025-11-30'
    GROUP BY 1
), ranked AS (
    SELECT c.session, s.permno, s.dlycap, row_number() OVER (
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
), top500 AS (
    SELECT session, permno, dlycap, cap_rank
    FROM ranked WHERE cap_rank <= 500
)
SELECT session, count(*) AS selected, count(DISTINCT permno) AS unique_shares,
       (sum(dlycap) FILTER (WHERE cap_rank <= 10) / sum(dlycap))::double precision
           AS share
FROM top500
GROUP BY session
ORDER BY session
"""


def main() -> None:
    """Require complete as-of cap universe and compare embargoed Brier scores."""
    with connect() as db:
        shares = query(db, SQL)
    if len(shares) != 324:
        raise ValueError(f"Expected 324 Nasdaq cap months, found {len(shares)}")
    print(
        f"SOURCE months={len(shares)} min_selected={shares['selected'].min()} "
        f"min_unique={shares['unique_shares'].min()} "
        f"first_share={shares['share'].iloc[0]:.7f} "
        f"last_share={shares['share'].iloc[-1]:.7f}",
        file=sys.stderr,
    )
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        months = monthly_concentration(total["QQQ"], shares, first, "2025-12-01")
        keys = list(months)
        for year in ("2000", "2008", "2020", "2022"):
            print(
                f"ALERTS {cohort} {year} "
                f"{[key for key in keys if key.startswith(year) and months[key].warning]}",
                file=sys.stderr,
            )
        for block, start, end in (
            ("development_2016_2020", "2016-01", "2020-12"),
            ("retrospective_2021_2025", "2021-01", "2025-12"),
        ):
            predictions: list[tuple[float, float, float, float, float]] = []
            alarms = 0
            for i, key in enumerate(keys):
                now = months[key]
                if not start <= key <= end or now.loss_event is None or now.price_trend is None:
                    continue
                mature = []
                for past in keys[:i]:
                    prior = months[past]
                    finish = prior.label_end
                    if finish is not None and finish < now.funding:
                        mature.append(prior)
                if len(mature) < 24:
                    continue
                baseline = (sum(bool(x.loss_event) for x in mature) + 1) / (len(mature) + 2)
                trend_group = [x for x in mature if x.price_trend is now.price_trend]
                trend = (
                    sum(bool(x.loss_event) for x in trend_group) + 1
                ) / (len(trend_group) + 2)
                group = [x for x in mature if x.warning is now.warning]
                standalone = (
                    sum(bool(x.loss_event) for x in group) + 1
                ) / (len(group) + 2)
                intersection = [x for x in group if x.price_trend is now.price_trend]
                combined = (
                    sum(bool(x.loss_event) for x in intersection) + 10 * trend
                ) / (len(intersection) + 10)
                predictions.append((
                    float(now.loss_event), baseline, trend, standalone, combined,
                ))
                alarms += now.warning
            if not predictions:
                raise ValueError(f"No mature {cohort} {block} scores")
            scored = np.array(predictions)
            brier = np.mean((scored[:, 1:] - scored[:, :1]) ** 2, axis=0)
            print(
                f"RESULT {cohort} {block} n={len(scored)} "
                f"events={int(scored[:, 0].sum())} alarms={alarms} "
                f"frequency={brier[0]:.7f} trend200={brier[1]:.7f} "
                f"cap_acceleration={brier[2]:.7f} cap_plus_trend={brier[3]:.7f} "
                f"adds_information={brier[2] < min(brier[:2]) and brier[3] < brier[1]}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
