"""Quarterly boosted forecasts of GLD minus QQQ next-12-month KRW returns."""

from dataclasses import dataclass

from sklearn.ensemble import HistGradientBoostingRegressor

from omq.strategies.ridge_baseline import MIN_TRAIN_MONTHS
from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel, monthly_samples

SPREAD_HURDLE = 0.10


@dataclass(frozen=True, slots=True)
class SpreadRun:
    schedule: dict[str, dict[str, float]]
    predictions: dict[str, float]
    means: dict[str, float]
    targets: dict[str, float]
    first_model_month: str


def monthly_spread_weights(
    data: RidgePanel, first_month: str, last_month: str
) -> SpreadRun:
    """Fit only completed labels; rotate only on a >10pp forecast advantage."""
    samples = monthly_samples(data, first_month, last_month, horizon_months=12)
    fallback = monthly_regime_weights(
        data.usd_returns["SPY"], first_month, last_month
    )
    spreads = samples.targets[:, 3] - samples.targets[:, 1]
    schedule: dict[str, dict[str, float]] = {}
    predictions: dict[str, float] = {}
    means: dict[str, float] = {}
    targets: dict[str, float] = {}
    first_model_index: int | None = None
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        if samples.label_ends[i] is not None:
            targets[key] = float(spreads[i])
        eligible = samples.available(i)
        if len(eligible) < MIN_TRAIN_MONTHS:
            schedule[key] = fallback[key]
            continue
        if first_model_index is None:
            first_model_index = i
        if (i - first_model_index) % 3 != 0:
            schedule[key] = schedule[f"{samples.months[i - 1]:%Y-%m}"]
            continue
        model = HistGradientBoostingRegressor(
            max_iter=80, learning_rate=0.05, max_leaf_nodes=5,
            min_samples_leaf=10, l2_regularization=1.0,
            random_state=42,
        )
        model.fit(samples.features[eligible], spreads[eligible])
        prediction = float(model.predict(samples.features[i:i + 1])[0])
        schedule[key] = (
            {"GLD": 0.9, "BIL": 0.1}
            if prediction > SPREAD_HURDLE
            else {"QQQ": 0.9, "BIL": 0.1}
        )
        predictions[key] = prediction
        means[key] = float(spreads[eligible].mean())
    return SpreadRun(
        schedule, predictions, means, targets, next(iter(predictions))
    )
