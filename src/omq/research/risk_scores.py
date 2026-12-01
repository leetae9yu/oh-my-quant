"""Pure tail-risk and moment scores for the frozen risk benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, pi, sqrt
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, t

Array = NDArray[np.float64]
T_DF: Final = 5


class RiskScoreError(ValueError):
    """Invalid input at a risk-metric boundary."""

    detail: str

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True, slots=True)
class TailForecast:
    """Lower-tail VaR and ES for one predictive distribution."""

    q: float
    e: float


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < 0.5:
        raise RiskScoreError("alpha must lie strictly between zero and one half")


def normal_tail(mean: float, variance: float, alpha: float) -> TailForecast:
    """Return lower-tail Gaussian VaR and ES."""
    _check_alpha(alpha)
    if not np.isfinite(variance) or variance <= 0:
        raise RiskScoreError("variance must be finite and positive")
    sigma = sqrt(variance)
    z = float(norm.ppf(alpha))
    return TailForecast(
        mean + sigma * z,
        mean - sigma * float(norm.pdf(z)) / alpha,
    )


def t5_tail(mean: float, variance: float, alpha: float) -> TailForecast:
    """Return VaR and ES for a variance-standardized Student t(5)."""
    _check_alpha(alpha)
    if not np.isfinite(variance) or variance <= 0:
        raise RiskScoreError("variance must be finite and positive")
    raw_q = float(t.ppf(alpha, T_DF))
    scale = sqrt(variance * (T_DF - 2) / T_DF)
    q = mean + scale * raw_q
    e = mean - scale * (
        (T_DF + raw_q * raw_q)
        / (T_DF - 1)
        * float(t.pdf(raw_q, T_DF))
        / alpha
    )
    return TailForecast(q, e)


def empirical_tail(history: Array, alpha: float) -> TailForecast:
    """Return empirical VaR and partial-boundary ES, including quantile atoms."""
    _check_alpha(alpha)
    values = np.asarray(history, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise RiskScoreError("empirical history must be a finite nonempty vector")
    q = float(np.quantile(values, alpha, method="inverted_cdf"))
    e = q - float(np.maximum(q - values, 0).mean()) / alpha
    return TailForecast(q, e)


def pinball(y: float, q: float, alpha: float) -> float:
    """Return the registered lower-tail quantile score."""
    _check_alpha(alpha)
    return (float(y <= q) - alpha) * (q - y)


def fz_score(y: float, q: float, e: float, alpha: float) -> float:
    """Return the registered general FZ score with G1(x)=x and G2(x)=exp(x)."""
    _check_alpha(alpha)
    if e > q:
        raise RiskScoreError("lower-tail ES must not exceed VaR")
    exceedance = float(y <= q)
    return pinball(y, q, alpha) + exp(e) * (
        e - q + exceedance * (q - y) / alpha - 1
    )


def qlike(y: float, mean: float, variance: float) -> float:
    """Score a conditional second moment around the shared forecast mean."""
    if not np.isfinite(variance) or variance <= 0:
        raise RiskScoreError("variance must be finite and positive")
    residual = y - mean
    return log(variance) + residual * residual / variance


def multivariate_qlike(
    observation: Array,
    mean: Array,
    covariance: Array,
) -> float:
    """Return logdet(Sigma) plus the Mahalanobis residual moment score."""
    y = np.asarray(observation, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    sigma = np.asarray(covariance, dtype=np.float64)
    if y.ndim != 1 or mu.shape != y.shape or sigma.shape != (len(y), len(y)):
        raise RiskScoreError("multivariate score inputs have incompatible shapes")
    sign, logdet = np.linalg.slogdet(sigma)
    if sign <= 0 or not np.isfinite(logdet):
        raise RiskScoreError("covariance must be positive definite")
    residual = y - mu
    return float(logdet + residual @ np.linalg.solve(sigma, residual))


def standard_normal_density(x: float) -> float:
    """Expose the Gaussian density for deterministic score-oracle tests."""
    return exp(-0.5 * x * x) / sqrt(2 * pi)
