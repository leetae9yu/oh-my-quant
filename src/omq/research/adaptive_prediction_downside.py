"""P03 HAR downside regression with training residual smearing."""

from dataclasses import dataclass

import numpy as np

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_prediction_common import Standardizer, finite
from omq.research.adaptive_types import Array


def har_features(returns: Array) -> Array:
    downside = np.minimum(returns, 0) ** 2
    result = np.full((*returns.shape, 4), np.nan)
    for column, horizon in enumerate((1, 5, 22, 63)):
        if len(returns) >= horizon:
            windows = np.lib.stride_tricks.sliding_window_view(downside, horizon, axis=0)
            result[horizon - 1:, :, column] = np.log(windows.mean(axis=-1) + 1e-8)
    return result


@dataclass(frozen=True, slots=True)
class DownsideModel:
    transform: Standardizer
    coefficients: Array
    intercept: float
    smearing: float

    def predict(self, values: Array) -> Array:
        prediction = np.exp(self.intercept + self.transform.apply(values) @ self.coefficients) * self.smearing
        return np.clip(finite(prediction, "P03_predict"), 1e-8, 0.04)


def fit_downside(values: Array, downside: Array) -> DownsideModel:
    """Ridge .1 on standardized slopes, with an unpenalized constant."""
    transform = Standardizer.fit(values)
    z = transform.apply(values)
    label = np.log(finite(downside, "P03_labels") + 1e-8)
    centered = z - z.mean(axis=0)
    try:
        beta = np.linalg.solve(
            centered.T @ centered + 0.1 * np.eye(z.shape[1]),
            centered.T @ (label - label.mean()),
        )
    except np.linalg.LinAlgError as error:
        raise AdaptiveNumericalError("P03_fit", str(error)) from error
    intercept = float(label.mean() - z.mean(axis=0) @ beta)
    residual = label - intercept - z @ beta
    smear = float(finite(np.exp(residual), "P03_smearing").mean())
    return DownsideModel(transform, finite(beta, "P03_fit"), intercept, smear)
