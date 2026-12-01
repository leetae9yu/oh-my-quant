"""QQQ drawdown-risk classifier with a fixed, asymmetric monthly allocation."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel, monthly_samples

QQQ_LOSS_THRESHOLD = -0.05
DEFENSIVE_PROBABILITY = 0.25
AGGRESSIVE = {"QQQ": 1.0}
DEFENSIVE = {"BIL": 1.0}


@dataclass(frozen=True, slots=True)
class RiskRun:
    schedule: dict[str, dict[str, float]]
    probabilities: dict[str, float]
    crash_labels: dict[str, bool]


def monthly_qqq_risk(
    data: RidgePanel, first_month: str, last_month: str
) -> RiskRun:
    """Trade QQQ unless a past-only tree flags a >5% next-month QQQ loss."""
    samples = monthly_samples(data, first_month, last_month)
    fallback = monthly_regime_weights(
        data.usd_returns["SPY"], first_month, last_month
    )
    schedule: dict[str, dict[str, float]] = {}
    probabilities: dict[str, float] = {}
    crash_labels: dict[str, bool] = {}
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        if samples.label_ends[i] is not None:
            crash_labels[key] = bool(samples.targets[i, 1] < QQQ_LOSS_THRESHOLD)
        eligible = samples.available(i)
        if len(eligible) < 60:
            schedule[key] = fallback[key]
            continue
        target = samples.targets[eligible, 1] < QQQ_LOSS_THRESHOLD
        if np.unique(target).size == 1:
            risk = float(target[0])
        else:
            model = ExtraTreesClassifier(
                n_estimators=128, max_depth=3, min_samples_leaf=8,
                class_weight="balanced", random_state=42, n_jobs=1,
            )
            model.fit(samples.features[eligible], target)
            risk = float(model.predict_proba(samples.features[i:i + 1])[0][1])
        probabilities[key] = risk
        schedule[key] = dict(
            DEFENSIVE if risk > DEFENSIVE_PROBABILITY else AGGRESSIVE
        )
    return RiskRun(schedule, probabilities, crash_labels)
