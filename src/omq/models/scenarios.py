"""Compose factor paths: random, forced regime/era sequences, or spliced history.

A scenario is a list of segments. Each segment either draws `weeks` from the
model with an optional forced regime and/or stock-bond era, or copies the
historical factor weeks between two dates. Segments are concatenated, so
"three calm years, then 2000's tech crash, then a 2022-style rate shock" is
three segments.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.models.factors import (
    WEEK, FactorModel, simulate_eras, simulate_factors, simulate_regimes, viterbi, weekly,
)


@dataclass(frozen=True, slots=True)
class Segment:
    weeks: int = 0
    regime: int | None = None
    era: int | None = None
    history: tuple[str, str] | None = None


def _history(model: FactorModel, days: pd.DatetimeIndex, span: tuple[str, str]) -> np.ndarray:
    first = int(days.searchsorted(pd.Timestamp(span[0])))
    last = int(days.searchsorted(pd.Timestamp(span[1]), side="right"))
    if last - first < WEEK:
        raise ValueError(f"History span {span} has fewer than {WEEK} sessions")
    return model.daily[first:first + (last - first) // WEEK * WEEK]


def compose(
    model: FactorModel, days: pd.DatetimeIndex, segments: list[Segment],
    rng: np.random.Generator, method: str = "bootstrap",
) -> np.ndarray:
    """Daily factor matrix for the concatenated segments."""
    return compose_labeled(model, days, segments, rng, method)[0]


def compose_labeled(
    model: FactorModel, days: pd.DatetimeIndex, segments: list[Segment],
    rng: np.random.Generator, method: str = "bootstrap",
) -> tuple[np.ndarray, NDArray[np.int64]]:
    """Factors plus each week's true regime (Viterbi-decoded for history)."""
    parts: list[np.ndarray] = []
    labels: list[NDArray[np.int64]] = []
    last_regime: int | None = None
    last_era: int | None = None
    for segment in segments:
        if segment.history is not None:
            parts.append(_history(model, days, segment.history))
            labels.append(viterbi(weekly(parts[-1]), model.hmm))
            last_regime = last_era = None
            continue
        regimes: NDArray[np.int64] = (
            np.full(segment.weeks, segment.regime, dtype=np.int64)
            if segment.regime is not None
            else simulate_regimes(model, segment.weeks, rng, last_regime)
        )
        eras: NDArray[np.int64] = (
            np.full(segment.weeks, segment.era, dtype=np.int64)
            if segment.era is not None
            else simulate_eras(model, segment.weeks, rng, last_era)
        )
        parts.append(simulate_factors(model, regimes, rng, method, eras))
        if segment.era is not None:
            # A forced era keeps the stock-bond correlation but must not also
            # impose that era's historical drift in yields for decades.
            parts[-1][:, 2:4] -= (
                parts[-1][:, 2:4].mean(axis=0) - model.daily[:, 2:4].mean(axis=0)
            )
        last_regime, last_era = int(regimes[-1]), int(eras[-1])
        labels.append(regimes)
    return np.vstack(parts), np.concatenate(labels)
