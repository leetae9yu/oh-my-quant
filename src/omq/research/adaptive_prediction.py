"""Frozen market-only P01-P06 preparation; never executes account policy.

All bundle history (including declared pre2000 core proxies) participates.
Fits occur at first-KST-weekday09 decisions, then each January, independently
of account start and cadence. Parameters activate only at the first completed
US close after fit_at, never retroactively. Unready rows remain NaN; the parent
account adapter applies C-F.
P05 consumes observed cash payouts, not estimated prelisting distributions.
"""

from typing import Literal, assert_never

import numpy as np

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_math import common_moments, mean_variance_target
from omq.research.adaptive_prediction_carry import carry_indices, carry_mean
from omq.research.adaptive_prediction_common import validate_bundle
from omq.research.adaptive_prediction_risk import prepare_risk
from omq.research.adaptive_prediction_supervised import prepare_supervised
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, PreparedSignals

type PredictionModel = Literal["P01", "P02", "P03", "P04", "P05", "P06"]


def prepare_prediction_signals(
    bundle: AdaptiveMarketBundle, features: FeaturePanel, model: PredictionModel,
) -> tuple[PreparedSignals, PreparedSignals]:
    """Return a pair; P06 scheduled-fit failures remain explicit dated flags.

    Other numerical failures raise AdaptiveNumericalError. An investor account
    requesting a flagged P06 origin fails rather than receiving warmup cash.
    """
    validate_bundle(bundle, features)
    match model:
        case "P01" | "P02" | "P04":
            return prepare_supervised(bundle, features, model)
        case "P03" | "P06":
            return prepare_risk(bundle, features, model)
        case "P05":
            n, k = bundle.learning_krw.shape
            weights = [np.full((n, k + 1), np.nan) for _ in range(2)]
            means = [np.full((n, k), np.nan) for _ in range(2)]
            ready = np.zeros(n, dtype=np.bool_)
            for t in range(n):
                indices = carry_indices(bundle, t)
                if not indices:
                    continue
                names = tuple(ASSETS[j] for j in indices)
                moments = common_moments(bundle, t, names)
                for arm, mean in enumerate((carry_mean(bundle, t, indices), moments.mean21)):
                    means[arm][t, list(indices)] = mean
                    weights[arm][t] = mean_variance_target(indices, mean, 21 * moments.covariance_daily)
                ready[t] = True
            return (
                PreparedSignals("P05", weights[0], np.ones(n, dtype=np.bool_), ready, {"mean21": means[0]}),
                PreparedSignals("C_P05", weights[1], np.ones(n, dtype=np.bool_), ready.copy(), {"mean21": means[1]}),
            )
        case unreachable:
            assert_never(unreachable)
