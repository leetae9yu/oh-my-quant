"""P02 frozen histogram quantiles and its training-only unconditional control."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_prediction_common import Standardizer, TrainingRows, finite
from omq.research.adaptive_types import ASSETS, Array

PROBABILITIES: Final = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
MASSES: Final = np.array([0.15, 0.225, 0.25, 0.225, 0.15])
SKLEARN_VERSION: Final = "1.9.1"


def empirical_quantiles(values: Array, weights: Array) -> Array:
    """Left-continuous inverse empirical CDF, retaining fractional origin mass."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order]) / weights.sum()
    positions = np.minimum(np.searchsorted(cumulative, PROBABILITIES), len(values) - 1)
    return values[order[positions]]


def quantile_moments(raw: Array, covariance21: Array) -> tuple[Array, Array]:
    ordered = np.sort(finite(raw, "P02_predict"), axis=1)
    return ordered @ MASSES, 0.5 * covariance21 + 0.5 * np.diag(np.minimum(ordered, 0) ** 2 @ MASSES)


@dataclass(frozen=True, slots=True)
class QuantileModel:
    transform: Standardizer
    regressors: tuple[HistGradientBoostingRegressor, ...]
    observed: Array
    unconditional: Array

    def predict(self, values: Array, indices: tuple[int, ...]) -> Array:
        # Fixed one-hot slots unseen at fit are also zero at prediction.
        one_hot = np.eye(len(ASSETS))[list(indices)] * self.observed
        design = np.column_stack((self.transform.apply(values), one_hot))
        return finite(np.column_stack([model.predict(design) for model in self.regressors]), "P02_predict")


def fit_quantiles(rows: TrainingRows) -> QuantileModel:
    if sklearn.__version__ != SKLEARN_VERSION:
        raise AdaptiveNumericalError("P02_version", f"requires sklearn {SKLEARN_VERSION}, got {sklearn.__version__}")
    transform = Standardizer.fit(rows.values)
    observed = np.zeros(len(ASSETS))
    observed[np.unique(rows.assets)] = 1
    design = np.column_stack((transform.apply(rows.values), np.eye(len(ASSETS))[rows.assets]))
    regressors: list[HistGradientBoostingRegressor] = []
    # Normalize row-average weight to1 for HGB's fixed leaf L2=1, while
    # retaining equal total mass per origin. P01 separately requires sum1.
    weights = rows.weights * len(rows.weights)
    for probability in PROBABILITIES:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=float(probability), max_iter=100,
            learning_rate=0.05, max_depth=2, max_leaf_nodes=4,
            min_samples_leaf=30, l2_regularization=1.0,
            max_bins=255, random_state=20261003,
            max_features=1.0,
        )
        # sklearn's inferred constructor annotations incorrectly narrow these
        # documented union parameters to str; set_params is its typed API.
        model.set_params(early_stopping=False, categorical_features=None)
        model.fit(design, rows.labels, sample_weight=weights)
        regressors.append(model)
    pooled = empirical_quantiles(rows.labels, rows.weights)
    unconditional = np.tile(pooled, (len(ASSETS), 1))
    for asset in np.unique(rows.assets):
        selected = rows.assets == asset
        unconditional[asset] = empirical_quantiles(rows.labels[selected], np.ones(selected.sum()))
    return QuantileModel(transform, tuple(regressors), observed, unconditional)
