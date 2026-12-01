"""Filtered run-length inference and causally scored covariance mixtures."""

from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
from scipy.special import gammaln

from omq.research.adaptive_allocation_geometry import allocation_indices, simplex_quadratic
from omq.research.adaptive_math import AdaptiveNumericalError, expand_target, mean_variance_target
from omq.research.adaptive_types import (
    ASSETS, GLOBAL, GROWTH, AdaptiveMarketBundle, Array, Mask, PreparedSignals,
)


@dataclass(frozen=True, slots=True)
class RunPosterior:
    probability: Array
    mean: Array
    kappa: Array
    alpha: Array
    beta: Array


def initial_posterior(size: int = 253) -> RunPosterior:
    probability = np.zeros(size)
    probability[0] = 1
    return RunPosterior(
        probability, np.zeros((size, 3)), np.full((size, 3), .01),
        np.full((size, 3), 3.), np.full((size, 3), 2.),
    )


def conjugate_update(state: RunPosterior, z: Array) -> tuple[Array, Array, Array, Array]:
    kappa = state.kappa + 1
    mean = (state.kappa * state.mean + z) / kappa
    alpha = state.alpha + .5
    beta = state.beta + state.kappa * (z - state.mean) ** 2 / (2 * kappa)
    return mean, kappa, alpha, beta


def predictive_log_density(state: RunPosterior, z: Array) -> Array:
    a, b, k = state.alpha, state.beta, state.kappa
    scale2 = b * (k + 1) / (a * k)
    density = (
        gammaln(a + .5) - gammaln(a) - .5 * np.log(2 * a * np.pi * scale2)
        - (a + .5) * np.log1p((z - state.mean) ** 2 / (2 * a * scale2))
    )
    return density.sum(axis=1)


def update_run_posterior(state: RunPosterior, z: Array, hazard: float) -> RunPosterior:
    """Reset uses today's prior likelihood, not the old segment likelihood.

    A size-one zero-hazard state is an unlimited sufficient-statistics control;
    it has no forced boundary and no discarded observations.
    """
    if hazard == 0:
        return RunPosterior(np.ones(1), *conjugate_update(state, z))
    prior = initial_posterior()
    mean, kappa, alpha, beta = (
        values.copy() for values in (prior.mean, prior.kappa, prior.alpha, prior.beta)
    )
    grown = conjugate_update(state, z)
    reset = conjugate_update(initial_posterior(1), z)
    for output, old, fresh in zip((mean, kappa, alpha, beta), grown, reset, strict=True):
        output[1:] = old[:-1]
        output[1] = fresh[0]
    log_probability = np.full(253, -np.inf)
    positive = state.probability > 0
    log_probability[positive] = np.log(state.probability[positive])
    branch = np.full(253, -np.inf)
    branch[1:] = log_probability[:-1] + np.log1p(-hazard) + predictive_log_density(state, z)[:-1]
    reset_mass = hazard * float(state.probability[:-1].sum()) + float(state.probability[-1])
    reset_log = np.log(reset_mass) + predictive_log_density(initial_posterior(1), z)[0]
    branch[1] = np.logaddexp(branch[1], reset_log)
    probability = np.exp(branch - np.logaddexp.reduce(branch))
    if not np.isfinite(probability).all():
        raise AdaptiveNumericalError("run-length filter", "nonfinite posterior")
    return RunPosterior(probability, mean, kappa, alpha, beta)


def posterior_moments(state: RunPosterior, scale: Array) -> tuple[Array, Array]:
    """Law of total variance, retaining covariance of between-run means."""
    component_mean = state.mean * scale
    component_variance = (
        state.beta * (state.kappa + 1) / ((state.alpha - 1) * state.kappa) * scale ** 2
    )
    mean = state.probability @ component_mean
    centered = component_mean - mean
    covariance = (
        np.diag(state.probability @ component_variance)
        + (centered * state.probability[:, None]).T @ centered
    )
    return np.clip(21 * mean, -.2, .2), 21 * covariance


def covariance_components(history: Array) -> Array:
    """Sample, normalized EWMA .94, normalized EWMA .99; common shrinkage."""
    covariance = [np.cov(history, rowvar=False, ddof=1)]
    for decay in (.94, .99):
        weights = decay ** np.arange(251, -1, -1, dtype=np.float64)
        weights /= weights.sum()
        centered = history - weights @ history
        covariance.append((centered * weights[:, None]).T @ centered)
    return np.array([
        .75 * c + .25 * np.diag(np.diag(c)) + 1e-10 * np.eye(len(c))
        for c in covariance
    ])


def covariance_score(components: Array, realized: Array) -> Array:
    sign, logdet = np.linalg.slogdet(components)
    if (sign <= 0).any():
        raise AdaptiveNumericalError("covariance score", "nonpositive determinant")
    score = logdet + np.einsum(
        "i,ki->k", realized, np.linalg.solve(components, np.broadcast_to(realized, (3, len(realized)))[..., None])[..., 0],
    )
    if not np.isfinite(score).all():
        raise AdaptiveNumericalError("covariance score", "nonfinite score")
    return score


def prepare_online(
    bundle: AdaptiveMarketBundle, model: Literal["P13", "P16"], computed: Mask,
) -> tuple[PreparedSignals, PreparedSignals]:
    n = len(computed)
    weights, controls = (np.full((n, len(ASSETS) + 1), np.nan) for _ in range(2))
    ready = np.zeros(n, dtype=np.bool_)
    forecasts: dict[str, Array] = {}
    control_forecasts: dict[str, Array] = {}
    match model:
        case "P13":
            posterior, zero = initial_posterior(), initial_posterior(1)
            updates = 0
            probability = np.full((n, 253), np.nan)
            age = np.full(n, np.nan)
            means, control_means = (np.full((n, 3), np.nan) for _ in range(2))
            covariance, control_covariance = (np.full((n, 3, 3), np.nan) for _ in range(2))
            forecasts.update(mean21=means, covariance21=covariance, run_probability=probability, updates=age)
            control_forecasts.update(mean21=control_means, covariance21=control_covariance, run_length=age)
            for t in range(252, n):
                indices = allocation_indices(bundle, t, GROWTH, 253)
                if len(indices) != 3:
                    continue
                past = bundle.learning_krw[t - 252:t, list(indices)]
                previous_sd = np.maximum(past.std(axis=0), .0001)
                z = bundle.learning_krw[t, list(indices)] / previous_sd
                posterior = update_run_posterior(posterior, z, 1 / 126)
                zero = update_run_posterior(zero, z, 0)
                updates += 1
                if not computed[t]:
                    continue
                sd = np.maximum(bundle.learning_krw[t - 251:t + 1, list(indices)].std(axis=0), .0001)
                means[t], covariance[t] = posterior_moments(posterior, sd)
                control_means[t], control_covariance[t] = posterior_moments(zero, sd)
                probability[t], age[t] = posterior.probability, updates
                if updates < 126:
                    continue
                weights[t] = mean_variance_target(indices, means[t], covariance[t])
                controls[t] = mean_variance_target(indices, control_means[t], control_covariance[t])
                ready[t] = True
        case "P16":
            score_weights = np.full((n, 3), np.nan)
            mean_scores = np.full((n, 3), np.nan)
            variances, control_variances = (np.full((n, len(ASSETS)), np.nan) for _ in range(2))
            forecasts.update(score_weights=score_weights, mean_score=mean_scores, variance21=variances)
            control_forecasts.update(score_weights=np.full((n, 3), np.nan), variance21=control_variances)
            last_indices: tuple[int, ...] = ()
            scores: list[Array] = []
            previous = np.empty((3, 0, 0))
            for t in range(377, n):
                indices = allocation_indices(bundle, t, GLOBAL, 378)
                if len(indices) < 3:
                    last_indices = ()
                    continue
                if indices != last_indices:
                    # Re-score every component on today's identical eligible vector.
                    scores = [
                        covariance_score(
                            covariance_components(bundle.learning_krw[s - 252:s, list(indices)]),
                            bundle.learning_krw[s, list(indices)],
                        )
                        for s in range(t - 125, t + 1)
                    ]
                else:
                    scores = [*scores[1:], covariance_score(previous, bundle.learning_krw[t, list(indices)])]
                previous = covariance_components(bundle.learning_krw[t - 251:t + 1, list(indices)])
                last_indices = indices
                if not computed[t]:
                    continue
                score = np.mean(scores, axis=0)
                mass = np.exp(-.5 * (score - score.min()))
                mixture = .05 + .85 * mass / mass.sum()
                c = np.mean(previous, axis=0)
                q = np.einsum("k,kij->ij", mixture, previous)
                weights[t] = expand_target(indices, np.r_[simplex_quadratic(q, np.zeros(len(indices))), 0])
                controls[t] = expand_target(indices, np.r_[simplex_quadratic(c, np.zeros(len(indices))), 0])
                score_weights[t], mean_scores[t] = mixture, score
                control_forecasts["score_weights"][t] = 1 / 3
                variances[t, list(indices)], control_variances[t, list(indices)] = 21 * np.diag(q), 21 * np.diag(c)
                ready[t] = True
        case unreachable:
            assert_never(unreachable)
    return (
        PreparedSignals(model, weights, computed, ready, forecasts),
        PreparedSignals(f"C_{model}", controls, computed.copy(), ready.copy(), control_forecasts),
    )
