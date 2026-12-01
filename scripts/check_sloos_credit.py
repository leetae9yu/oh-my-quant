"""Screen archived bank-loan supply/demand warnings against QQQ KRW drawdowns.

Usage: uv run python -m scripts.check_sloos_credit
Retrospective model-development diagnostic, not a taxed trading backtest.
Never use a newer release's historical chart rows to backfill older decisions.
No policy is promoted without incremental mature-label skill in BOTH
2016–2020 and 2021–2025 blocks for BOTH 2000 and 2007 cohorts.
"""

from datetime import date
import sys

import numpy as np

from omq.strategies.sloos_credit import monthly_credit_warning
from scripts.check_sloos_source import collect_readings
from scripts.run_ridge_baseline import features


def main() -> None:
    """Compare a frozen quarterly warning with expanding past-only baselines."""
    readings = collect_readings()
    usd = features.usd_returns["QQQ"]
    krw = features.krw_returns["QQQ"].reindex(usd.index)
    closes = list(usd.index)
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        months = monthly_credit_warning(
            closes, usd.to_numpy(dtype=float), krw.to_numpy(dtype=float),
            readings, date.fromisoformat(first), date(2025, 12, 1),
        )
        keys = list(months)
        for block, start, end in (
            ("development_2016_2020", "2016-01", "2020-12"),
            ("retrospective_2021_2025", "2021-01", "2025-12"),
        ):
            predictions: list[tuple[float, float, float, float, float]] = []
            alerts: set[str] = set()
            alert_months = 0
            for i, key in enumerate(keys):
                now = months[key]
                if not start <= key <= end or now.loss_event is None or now.price_trend is None:
                    continue
                mature = [
                    months[past] for past in keys[:i]
                    if (label_end := months[past].label_end) is not None
                    and label_end < now.funding
                ]
                if len(mature) < 24:
                    continue
                baseline = (sum(bool(x.loss_event) for x in mature) + 1) / (len(mature) + 2)
                trend_group = [x for x in mature if x.price_trend is now.price_trend]
                trend = (sum(bool(x.loss_event) for x in trend_group) + 1) / (len(trend_group) + 2)
                same = [x for x in mature if x.warning is now.warning]
                credit = (sum(bool(x.loss_event) for x in same) + 1) / (len(same) + 2)
                combined = [x for x in same if x.price_trend is now.price_trend]
                credit_trend = (
                    sum(bool(x.loss_event) for x in combined) + 10 * trend
                ) / (len(combined) + 10)
                predictions.append((
                    float(now.loss_event), baseline, trend, credit, credit_trend,
                ))
                if now.warning:
                    alerts.add(now.source)
                    alert_months += 1
            if not predictions:
                raise ValueError(f"No matured {cohort} {block} credit predictions")
            scored = np.array(predictions)
            brier = np.mean((scored[:, 1:] - scored[:, :1]) ** 2, axis=0)
            # Repeated monthly observations of one quarterly survey are not
            # independent evidence from several warning episodes.
            passes = (
                len(alerts) >= 2
                and brier[2] < min(brier[:2])
                and brier[3] < brier[1]
            )
            print(
                f"RESULT {cohort} {block} n={len(scored)} "
                f"events={int(scored[:, 0].sum())} alert_months={alert_months} "
                f"distinct_alert_releases={len(alerts)} "
                f"frequency={brier[0]:.7f} trend200_usd={brier[1]:.7f} "
                f"credit={brier[2]:.7f} credit_plus_trend={brier[3]:.7f} "
                f"adds_information={passes}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
