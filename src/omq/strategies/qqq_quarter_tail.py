"""Fixed quarterly QQQ three-month downside-event allocation."""

from dataclasses import dataclass
from typing import Final

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel, monthly_samples

LOSS_THRESHOLD: Final = -0.10
MIN_TRAIN_MONTHS: Final = 60
DEFENSIVE_PROBABILITY: Final = 0.5
DEFAULT: Final = {"QQQ": 0.9, "BIL": 0.1}
DEFENSIVE: Final = {"BIL": 1.0}


@dataclass(frozen=True, slots=True)
class QuarterTailRun:
    schedule: dict[str, dict[str, float]]
    probabilities: dict[str, float]
    frequencies: dict[str, float]
    labels: dict[str, bool]
    first_model_month: str


def quarterly_qqq_tail_weights(
    data: RidgePanel, first_month: str, last_month: str,
) -> QuarterTailRun:
    """Fit on completed three-month labels and hold each choice for three buys."""
    samples = monthly_samples(data, first_month, last_month, horizon_months=3)
    fallback = monthly_regime_weights(
        data.usd_returns["SPY"], first_month, last_month,
    )
    events = samples.targets[:, 1] <= LOSS_THRESHOLD
    schedule: dict[str, dict[str, float]] = {}
    probabilities: dict[str, float] = {}
    frequencies: dict[str, float] = {}
    labels = {
        f"{month:%Y-%m}": bool(events[i])
        for i, month in enumerate(samples.months)
        if samples.label_ends[i] is not None
    }
    first_model_index: int | None = None
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        eligible = samples.available(i)
        if len(eligible) < MIN_TRAIN_MONTHS:
            schedule[key] = fallback[key]
            continue
        if first_model_index is None:
            first_model_index = i
        if (i - first_model_index) % 3:
            schedule[key] = schedule[f"{samples.months[i - 1]:%Y-%m}"]
            continue
        target = events[eligible]
        frequencies[key] = float(target.mean())
        if np.unique(target).size == 1:
            probability = frequencies[key]
        else:
            model = ExtraTreesClassifier(
                n_estimators=64, max_depth=4, min_samples_leaf=6,
                random_state=42, n_jobs=1,
            )
            model.fit(samples.features[eligible], target)
            probability = float(model.predict_proba(samples.features[i:i + 1])[0][1])
        probabilities[key] = probability
        schedule[key] = dict(
            DEFENSIVE if probability > DEFENSIVE_PROBABILITY else DEFAULT
        )
    return QuarterTailRun(
        schedule, probabilities, frequencies, labels, next(iter(probabilities)),
    )
