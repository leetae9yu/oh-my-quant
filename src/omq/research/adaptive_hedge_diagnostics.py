"""Historical P11 covariance summaries at actual ready account decisions."""

from collections.abc import Sequence
from typing import Final, TypedDict, cast

import numpy as np

from omq.research.adaptive_budget_math import normalized_basket_covariance
from omq.research.adaptive_types import ASSETS, Array, PreparedSignals

P11_NAMES: Final = ("QQQ", "GLD", "IEF", "TLT", "BIL")


class HedgeCovarianceRow(TypedDict):
    conditioning: str
    hedge: str
    ready_origins: int
    observations: int
    unavailable_diagnostics: int
    mean_covariance: float
    min_covariance: float
    max_covariance: float
    scope: str
    origin_sampling: str
    interpretation: str


class HedgeReportRow(HedgeCovarianceRow):
    cohort: str
    policy: str


def hedge_covariance_rows(
    signal: PreparedSignals, origins: Sequence[tuple[int, Array]],
) -> list[HedgeCovarianceRow]:
    """Summarize the same decision-origin covariance inputs for each hedge."""
    rows: list[HedgeCovarianceRow] = []
    for conditioning, covariance in (
        ("unconditional", signal.forecasts["unconditional_covariance"]),
        ("QQQ_worst10pct", signal.forecasts["tail_covariance"]),
    ):
        values: dict[str, list[float]] = {
            name: [] for name in (*P11_NAMES[1:], "normalized_hedge_basket")
        }
        unavailable = {name: 0 for name in values}
        for origin, final_weights in origins:
            matrix = cast(Array, covariance[origin])
            for slot, name in enumerate(P11_NAMES[1:], start=1):
                value = matrix.item((0, slot))
                if np.isfinite(value):
                    values[name].append(value)
                else:
                    unavailable[name] += 1
            hedge_weights = np.asarray([
                final_weights.item(ASSETS.index(name)) for name in P11_NAMES[1:]
            ])
            basket = normalized_basket_covariance(hedge_weights, matrix[0, 1:])
            if basket is not None:
                values["normalized_hedge_basket"].append(basket)
            else:
                unavailable["normalized_hedge_basket"] += 1
        for hedge, observed in values.items():
            array = np.asarray(observed, dtype=float)
            rows.append({
                "conditioning": conditioning, "hedge": hedge, "ready_origins": len(origins),
                "observations": len(array), "unavailable_diagnostics": unavailable[hedge],
                "mean_covariance": float(array.mean()) if len(array) else float("nan"),
                "min_covariance": min(observed) if observed else float("nan"),
                "max_covariance": max(observed) if observed else float("nan"),
                "scope": "HISTORICAL-INPUT-SELECTION", "origin_sampling": "ready_account_decisions",
                "interpretation": "Historical covariance input; missing/new assets are omitted, not zero-filled.",
            })
    return rows
