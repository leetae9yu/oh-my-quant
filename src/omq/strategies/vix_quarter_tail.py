"""Fixed VIX-augmented quarterly QQQ downside-event allocation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from omq.strategies.qqq_quarter_tail import (
    DEFAULT, DEFENSIVE, DEFENSIVE_PROBABILITY, LOSS_THRESHOLD, MIN_TRAIN_MONTHS,
    QuarterTailRun,
)
from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel, monthly_samples


@dataclass(frozen=True, slots=True)
class VixCoverageError(ValueError):
    first_required: pd.Timestamp
    last_required: pd.Timestamp
    first_available: pd.Timestamp
    last_available: pd.Timestamp

    def __str__(self) -> str:
        return (
            f"VIX coverage {self.first_available:%Y-%m-%d}.."
            f"{self.last_available:%Y-%m-%d} does not cover required "
            f"{self.first_required:%Y-%m-%d}..{self.last_required:%Y-%m-%d}"
        )


def vix_features(
    data: RidgePanel, first_month: str, last_month: str, vix: pd.Series,
) -> np.ndarray:
    """Append as-of VIX close and its 21-VIX-session change to the old eight."""
    samples = monthly_samples(data, first_month, last_month, horizon_months=3)
    closes = pd.DatetimeIndex(data.usd_returns.index)
    us_days = closes.tz_convert("America/New_York").tz_localize(None).normalize()
    dates = pd.DatetimeIndex(vix.index)
    if not dates.is_unique or not dates.is_monotonic_increasing or vix.isna().any():
        raise ValueError("VIX dates must be unique, sorted, and have a CLOSE")
    buy_positions = np.array(
        [int(closes.searchsorted(funding, side="right")) for funding in samples.fundings]
    )
    required = us_days[buy_positions - 2]
    positions = dates.searchsorted(required, side="right") - 1
    if (
        len(dates) < 22 or np.min(positions) < 21
        or dates[-1] < required[-1]
    ):
        raise VixCoverageError(required[0], required[-1], dates[0], dates[-1])
    if not dates[positions].equals(pd.DatetimeIndex(required)):
        raise VixCoverageError(required[0], required[-1], dates[0], dates[-1])
    levels = vix.to_numpy(dtype=float)
    current = levels[positions]
    prior = levels[positions - 21]
    return np.column_stack((samples.features, current, current / prior - 1))


def quarterly_vix_tail_weights(
    data: RidgePanel, first_month: str, last_month: str, vix: pd.Series,
) -> QuarterTailRun:
    """Refit quarterly on 60+ completed labels, retaining the old cold start."""
    samples = monthly_samples(data, first_month, last_month, horizon_months=3)
    features = vix_features(data, first_month, last_month, vix)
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
            model.fit(features[eligible], target)
            probability = float(model.predict_proba(features[i:i + 1])[0][1])
        probabilities[key] = probability
        schedule[key] = dict(
            DEFENSIVE if probability > DEFENSIVE_PROBABILITY else DEFAULT
        )
    return QuarterTailRun(
        schedule, probabilities, frequencies, labels, next(iter(probabilities)),
    )
