"""Non-selected context references, excluded from the72-hypothesis family."""

from typing import Final, Literal, assert_never

import numpy as np

from omq.research.adaptive_math import eligible_indices
from omq.research.adaptive_prediction_carry import carry_indices
from omq.research.adaptive_types import ASSETS, GLOBAL, GROWTH, SECTORS, AdaptiveMarketBundle, PreparedSignals

CONTEXTS: Final = ("C_G", "C_A", "C_S", "C_B", "C_L")
type ContextName = Literal["C_G", "C_A", "C_S", "C_B", "C_L"]


def prepare_context(bundle: AdaptiveMarketBundle, name: ContextName) -> PreparedSignals:
    n = len(bundle.native.closes)
    weights = np.full((n, len(ASSETS) + 1), np.nan)
    ready = np.zeros(n, dtype=np.bool_)
    for t in range(n):
        match name:
            case "C_G" | "C_L":
                if len(eligible_indices(bundle, t, GROWTH)) != 3:
                    continue
                target = {"QQQ": .6, "GLD": .2, "BIL": .2} if name == "C_G" else {
                    "QQQ": .5, "QLD": .25, "GLD": .15, "BIL": .1,
                }
            case "C_A":
                indices = eligible_indices(bundle, t, GLOBAL)
                if len(indices) < 3:
                    continue
                target = {ASSETS[j]: 1 / len(indices) for j in indices}
            case "C_S":
                if len(eligible_indices(bundle, t, SECTORS)) != 9:
                    continue
                target = {ticker: 1 / 9 for ticker in SECTORS}
            case "C_B":
                indices = carry_indices(bundle, t)
                if not indices:
                    continue
                target = {ASSETS[j]: 1 / len(indices) for j in indices}
            case unreachable:
                assert_never(unreachable)
        weights[t] = 0
        for ticker, weight in target.items():
            weights[t, ASSETS.index(ticker)] = weight
        ready[t] = True
    # C-L remains nominal; shared account mapping applies actual QLD access.
    return PreparedSignals(name, weights, np.ones(n, dtype=np.bool_), ready, {})
