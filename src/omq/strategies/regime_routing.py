"""Route monthly targets by a weekly regime signal, fixed before evaluation.

Regime roles come from HMM parameters by a fixed rule, so refitted models
(whose state order can change) route consistently: the lowest SPY mean is the
crisis regime, the lowest growth-spread mean among the rest is the tech bear,
every other regime is a bull. A bear month is one whose signal is bear or
crisis. The signal for a funding month is the weekly signal of the last
complete week whose final close precedes the funding.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.models.factors import HMM, WEEK
from omq.strategies.hedge_routing import Weights, fundings

BULL, BEAR, CRISIS = 0, 1, 2


def regime_roles(hmm: HMM) -> NDArray[np.int64]:
    """Role (BULL/BEAR/CRISIS) of each HMM state from its weekly means."""
    roles = np.full(len(hmm.start), BULL, dtype=np.int64)
    crisis = int(np.argmin(hmm.means[:, 0]))
    roles[crisis] = CRISIS
    others = [k for k in range(len(roles)) if k != crisis]
    roles[min(others, key=lambda k: hmm.means[k, 1])] = BEAR
    return roles


def monthly_signal(
    closes: pd.DatetimeIndex, weekly_bear: NDArray[np.bool_], first: str, last: str,
) -> dict[str, bool]:
    """Bear flag per funding month; week w ends at close index (w + 1) * 5."""
    signal: dict[str, bool] = {}
    for funding in fundings(first, last):
        seen = int(closes.searchsorted(funding, side="right")) - 1
        week = seen // WEEK - 1
        signal[f"{funding:%Y-%m}"] = bool(weekly_bear[week]) if week >= 0 else False
    return signal


def route(
    signal: Mapping[str, bool], bull: Weights, bear: Mapping[str, Weights],
) -> dict[str, Weights]:
    """Bull target in calm months, that month's bear target otherwise."""
    return {
        month: dict(bear[month]) if is_bear else dict(bull)
        for month, is_bear in signal.items()
    }


def stationary_bear_share(hmm: HMM) -> float:
    """Long-run share of weeks in bear or crisis roles (the Markov chain's
    stationary distribution); used as an early-warning filter threshold."""
    values, vectors = np.linalg.eig(hmm.transition.T)
    stationary = np.real(vectors[:, int(np.argmin(np.abs(values - 1)))])
    stationary = stationary / stationary.sum()
    return float(stationary[regime_roles(hmm) != BULL].sum())


def route_by_era(
    signal: Mapping[str, bool], era: Mapping[str, bool], bull: Weights,
    calm_bear: Weights, co_decline_bear: Weights,
) -> dict[str, Weights]:
    """Bear months use `co_decline_bear` while the stock-bond era flag is on."""
    return {
        month: (dict(co_decline_bear) if era[month] else dict(calm_bear))
        if is_bear else dict(bull)
        for month, is_bear in signal.items()
    }


def bear_share(signal: Mapping[str, bool]) -> float:
    values: Sequence[bool] = list(signal.values())
    return float(np.mean(values)) if values else 0.0
