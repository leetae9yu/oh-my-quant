"""Retrospective, non-trading QQQ downside warning from traded dollar volume.

Usage: uv run python -m scripts.check_volume_pressure
Both fixed warnings must improve mature Brier in both evaluation blocks over
expanding event frequency and QQQ's prior 200-session price trend. Prices,
ETF creations and broker fills are distinct; this is not a portfolio test.
"""

import sys

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.data.wrds_conn import connect, query
from omq.strategies.volume_pressure import monthly_volume_pressure
from scripts.run_taxed_dotcom_benchmarks import total

MIN_MATURED = 24


def observed_qqq_dollar_volume(qqq: pd.Series) -> pd.Series:
    """Load observed CRSP QQQ secondary-market turnover without persisting rows."""
    with connect() as db:
        raw = query(db, """
            select dlycaldt as date, dlyprcvol as dollar_volume
            from crsp.dsf_v2
            where permno = 86755 and dlycaldt between '1999-04-01' and '2025-12-31'
            order by dlycaldt
        """)
    dated = kst_closes(pd.DatetimeIndex(raw["date"]))
    volume = pd.Series(raw["dollar_volume"].astype(float).to_numpy(), index=dated)
    if not qqq.index.isin(volume.index).all() or len(raw) != 6730:
        raise ValueError("QQQ CRSP dollar-volume sessions do not cover ETF return panel")
    return volume.reindex(qqq.index)


def main() -> None:
    """Score only labels whose 63-session outcomes matured before each decision."""
    qqq = total["QQQ"]
    aligned = observed_qqq_dollar_volume(qqq)
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        months = monthly_volume_pressure(qqq, aligned, first, "2025-12-01")
        keys = list(months)
        invalid = [key for key in keys if months[key].concentration is None]
        print(
            f"SOURCE cohort={cohort} months={len(keys)} invalid_volume_months={invalid}",
            file=sys.stderr,
        )
        for block, start, end in (
            ("development_2016_2020", "2016-01", "2020-12"),
            ("retrospective_2021_2025", "2021-01", "2025-12"),
        ):
            for signal in ("concentration", "burst"):
                predictions: list[tuple[float, float, float, float, float]] = []
                alerts = 0
                for i, key in enumerate(keys):
                    now = months[key]
                    warning = now.concentration if signal == "concentration" else now.burst
                    if not start <= key <= end or now.loss_event is None or warning is None:
                        continue
                    history = [months[earlier] for earlier in keys[:i + 1]]
                    mature = [
                        prior for prior in history[:-1]
                        if prior.label_end is not None and prior.label_end < now.funding
                    ]
                    if len(mature) < MIN_MATURED or now.price_trend is None:
                        continue
                    baseline = (sum(bool(x.loss_event) for x in mature) + 1) / (len(mature) + 2)
                    trend_group = [x for x in mature if x.price_trend is now.price_trend]
                    trend = (sum(bool(x.loss_event) for x in trend_group) + 1) / (len(trend_group) + 2)
                    group = [
                        x for x in mature
                        if (x.concentration if signal == "concentration" else x.burst) is warning
                    ]
                    standalone = (sum(bool(x.loss_event) for x in group) + 1) / (len(group) + 2)
                    intersection = [
                        x for x in group if x.price_trend is now.price_trend
                    ]
                    combined = (
                        sum(bool(x.loss_event) for x in intersection) + 10 * trend
                    ) / (len(intersection) + 10)
                    predictions.append((
                        float(now.loss_event), baseline, trend, standalone, combined,
                    ))
                    alerts += warning
                if not predictions:
                    raise ValueError(f"No mature {cohort} {block} {signal} scores")
                scores = np.array(predictions)
                brier = np.mean((scores[:, 1:] - scores[:, :1]) ** 2, axis=0)
                print(
                    f"RESULT {cohort} {block} {signal} "
                    f"n={len(scores)} events={int(scores[:, 0].sum())} alerts={alerts} "
                    f"frequency={brier[0]:.7f} trend200={brier[1]:.7f} "
                    f"volume={brier[2]:.7f} volume_plus_trend={brier[3]:.7f} "
                    f"adds_information={brier[2] < min(brier[:2]) and brier[3] < brier[1]}",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
