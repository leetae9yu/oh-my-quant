"""Monthly, past-only Ridge return forecasts for buy-only KRW DCA."""

from dataclasses import dataclass

import numpy as np

from omq.strategies.mean_reversion import RISK_TICKERS
from omq.strategies.training_data import RidgePanel, monthly_samples

ALPHAS = (0.1, 1.0, 10.0)
MIN_TRAIN_MONTHS = 60
VALIDATION_MONTHS = 24
FIXED_START = {"SPY": 0.4, "QQQ": 0.4, "BIL": 0.2}


@dataclass(frozen=True, slots=True)
class RidgeResult:
    schedule: dict[str, dict[str, float]]
    trained_months: dict[str, int]
    alphas: dict[str, float]
    predictions: dict[str, tuple[float, ...]]
    mean_predictions: dict[str, tuple[float, ...]]
    targets: dict[str, tuple[float, ...]]


def _ridge_predict(
    x: np.ndarray, y: np.ndarray, query: np.ndarray, alpha: float
) -> np.ndarray:
    """Fit an intercept and penalized slopes after scaling training inputs only."""
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    design = (x - center) / scale
    coefficients = np.linalg.solve(
        design.T @ design + alpha * np.eye(design.shape[1]),
        design.T @ (y - y.mean(axis=0)),
    )
    return y.mean(axis=0) + (query - center) / scale @ coefficients


def monthly_ridge_weights(
    data: RidgePanel,
    first_month: str,
    last_month: str,
) -> RidgeResult:
    """Refit monthly using labels whose ending buy close precedes KST funding."""
    samples = monthly_samples(data, first_month, last_month)

    schedule: dict[str, dict[str, float]] = {}
    trained_months: dict[str, int] = {}
    alphas: dict[str, float] = {}
    predictions: dict[str, tuple[float, ...]] = {}
    mean_predictions: dict[str, tuple[float, ...]] = {}
    known_targets: dict[str, tuple[float, ...]] = {}
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        if samples.label_ends[i] is not None:
            known_targets[key] = tuple(float(value) for value in samples.targets[i])
        eligible = samples.available(i)
        trained_months[key] = len(eligible)
        if len(eligible) < MIN_TRAIN_MONTHS:
            schedule[key] = dict(FIXED_START)
            continue

        x, y = samples.features[eligible], samples.targets[eligible]
        train_end = len(eligible) - VALIDATION_MONTHS
        alpha = min(
            ALPHAS,
            key=lambda candidate: float(np.mean((
                _ridge_predict(
                    x[:train_end], y[:train_end], x[train_end:], candidate
                ) - y[train_end:]
            ) ** 2)),
        )
        prediction = _ridge_predict(x, y, samples.features[i:i + 1], alpha)[0]
        leaders = np.argsort(-prediction, kind="stable")[:2]
        schedule[key] = {
            RISK_TICKERS[int(leaders[0])]: 0.4,
            RISK_TICKERS[int(leaders[1])]: 0.4,
            "BIL": 0.2,
        }
        alphas[key] = alpha
        predictions[key] = tuple(float(value) for value in prediction)
        mean_predictions[key] = tuple(float(value) for value in y.mean(axis=0))
    return RidgeResult(
        schedule, trained_months, alphas, predictions, mean_predictions, known_targets
    )
