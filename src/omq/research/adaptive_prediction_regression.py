"""Frozen P01 partial pooling and P04 symmetric soft-label pair ranking."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_prediction_common import Standardizer, TrainingRows, finite
from omq.research.adaptive_types import ASSETS, Array


@dataclass(frozen=True, slots=True)
class ResidualModel:
    transform: Standardizer
    shared: Array
    deviations: Array
    intercepts: Array

    def predict(self, values: Array, indices: tuple[int, ...]) -> Array:
        selected = list(indices)
        z = self.transform.apply(values)
        result = self.intercepts[selected] + np.sum(z * (self.shared + self.deviations[selected]), axis=1)
        for i, asset in enumerate(indices):
            if asset == ASSETS.index("SPY"):
                result[i] = 0
        return finite(result, "P01_predict")


def fit_residual(rows: TrainingRows) -> ResidualModel:
    """Solve mean-loss ridge exactly; unobserved asset coefficients stay zero."""
    transform = Standardizer.fit(rows.values)
    z = transform.apply(rows.values)
    width = z.shape[1]
    design = np.zeros((len(z), width + len(ASSETS) * (width + 1)))
    design[:, :width] = z
    for asset in np.unique(rows.assets):
        selected = rows.assets == asset
        offset = width + int(asset) * (width + 1)
        design[selected, offset:offset + width] = z[selected]
        design[selected, offset + width] = 1
    penalty = np.r_[np.full(width, 0.1), np.ones(len(ASSETS) * (width + 1))]
    gram = design.T @ (rows.weights[:, None] * design) + np.diag(penalty)
    rhs = design.T @ (rows.weights * rows.labels)
    try:
        coefficients = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError as error:
        raise AdaptiveNumericalError("P01_fit", str(error)) from error
    finite(coefficients, "P01_fit")
    per_asset = coefficients[width:].reshape(len(ASSETS), width + 1)
    return ResidualModel(transform, coefficients[:width], per_asset[:, :width], per_asset[:, width])


@dataclass(frozen=True, slots=True)
class PairSample:
    differences: Array
    labels: Array
    weights: Array


def pair_sample(rows: TrainingRows, standardized: Array) -> PairSample:
    """Both directions carry half mass, including exact .5 utility ties."""
    differences: list[Array] = []
    labels: list[Array] = []
    weights: list[Array] = []
    origins = np.unique(rows.origins)
    for origin in origins:
        selected = np.flatnonzero(rows.origins == origin)
        left, right = np.triu_indices(len(selected), 1)
        i, j = selected[left], selected[right]
        difference = standardized[i] - standardized[j]
        response = 0.5 + 0.5 * np.sign(rows.labels[i] - rows.labels[j])
        differences.extend((difference, -difference))
        labels.extend((response, 1 - response))
        weights.extend((np.full(len(i), 1 / (2 * len(i) * len(origins))),) * 2)
    return PairSample(np.vstack(differences), np.concatenate(labels), np.concatenate(weights))


def pair_loss(beta: Array, sample: PairSample) -> tuple[float, Array]:
    score = sample.differences @ beta
    loss = sample.weights @ (np.logaddexp(0, score) - sample.labels * score)
    gradient = sample.differences.T @ (sample.weights * (expit(score) - sample.labels))
    return float(loss + 0.1 * (beta @ beta)), gradient + 0.2 * beta


@dataclass(frozen=True, slots=True)
class RankingModel:
    transform: Standardizer
    beta: Array
    mean_utility: Array

    def predict(self, values: Array) -> Array:
        return finite(self.transform.apply(values) @ self.beta, "P04_predict")


def fit_ranking(rows: TrainingRows) -> RankingModel:
    transform = Standardizer.fit(rows.values)
    sample = pair_sample(rows, transform.apply(rows.values))
    result = minimize(
        lambda beta: pair_loss(beta, sample), np.zeros(rows.values.shape[1]),
        jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9},
    )
    if not result.success:
        raise AdaptiveNumericalError("P04_fit", str(result.message))
    mean = np.full(len(ASSETS), rows.weights @ rows.labels)
    for asset in np.unique(rows.assets):
        selected = rows.assets == asset
        # Within one asset there is exactly one row per mature origin.
        mean[asset] = rows.labels[selected].mean()
    return RankingModel(transform, finite(np.asarray(result.x), "P04_fit"), mean)
