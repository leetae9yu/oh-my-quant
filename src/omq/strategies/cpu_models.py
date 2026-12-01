"""Past-only CPU learners compared under the same DCA allocation contract."""

from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from omq.strategies.mean_reversion import RISK_TICKERS
from omq.strategies.ridge_baseline import MIN_TRAIN_MONTHS
from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel, monthly_samples

ModelKind = Literal["extra_trees", "knn"]


@dataclass(frozen=True, slots=True)
class ModelRun:
    schedule: dict[str, dict[str, float]]
    predictions: dict[str, tuple[float, ...]]
    means: dict[str, tuple[float, ...]]
    targets: dict[str, tuple[float, ...]]
    first_model_month: str


def predict_one(
    x: np.ndarray, y: np.ndarray, query: np.ndarray, kind: ModelKind
) -> np.ndarray:
    """Fit a small deterministic model on completed historical labels."""
    match kind:
        case "extra_trees":
            model = ExtraTreesRegressor(
                n_estimators=64, max_depth=4, min_samples_leaf=6,
                max_features=0.75, random_state=42, n_jobs=1,
            )
            model.fit(x, y)
            return model.predict(query)[0]
        case "knn":
            scaler = StandardScaler().fit(x)
            model = KNeighborsRegressor(n_neighbors=15, weights="uniform")
            model.fit(scaler.transform(x), y)
            return model.predict(scaler.transform(query))[0]
        case unreachable:
            assert_never(unreachable)


def monthly_model_weights(
    data: RidgePanel,
    first_month: str,
    last_month: str,
    kind: ModelKind,
) -> ModelRun:
    """Use a 63-day causal switch until 60 completed monthly labels exist."""
    samples = monthly_samples(data, first_month, last_month)
    fallback = monthly_regime_weights(
        data.usd_returns["SPY"], first_month, last_month
    )
    schedule: dict[str, dict[str, float]] = {}
    predictions: dict[str, tuple[float, ...]] = {}
    means: dict[str, tuple[float, ...]] = {}
    targets: dict[str, tuple[float, ...]] = {}
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        if samples.label_ends[i] is not None:
            targets[key] = tuple(float(value) for value in samples.targets[i])
        eligible = samples.available(i)
        if len(eligible) < MIN_TRAIN_MONTHS:
            schedule[key] = fallback[key]
            continue
        x, y = samples.features[eligible], samples.targets[eligible]
        forecast = predict_one(x, y, samples.features[i:i + 1], kind)
        leaders = np.argsort(-forecast, kind="stable")[:2]
        schedule[key] = {
            RISK_TICKERS[int(leaders[0])]: 0.4,
            RISK_TICKERS[int(leaders[1])]: 0.4,
            "BIL": 0.2,
        }
        predictions[key] = tuple(float(value) for value in forecast)
        means[key] = tuple(float(value) for value in y.mean(axis=0))
    return ModelRun(schedule, predictions, means, targets, next(iter(predictions)))
