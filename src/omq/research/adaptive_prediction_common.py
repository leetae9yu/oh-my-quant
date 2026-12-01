"""Causal calendars, training rows and training-only prediction transforms."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array, Mask

MIN_ORIGINS: Final = 104
MAX_ORIGINS: Final = 520


def finite(values: Array, operation: str) -> Array:
    """A failed calculation is never a readiness fallback."""
    if not np.isfinite(values).all():
        raise AdaptiveNumericalError(operation, "nonfinite input or prediction")
    return values


@dataclass(frozen=True, slots=True)
class Standardizer:
    mean: Array
    scale: Array

    @classmethod
    def fit(cls, values: Array) -> "Standardizer":
        finite(values, "standardization")
        return cls(
            finite(values.mean(axis=0), "standardization_mean"),
            finite(values.std(axis=0), "standardization_scale"),
        )

    def apply(self, values: Array) -> Array:
        centered = finite(values, "standardization") - self.mean
        return np.clip(np.divide(
            centered, self.scale, out=np.zeros_like(centered), where=self.scale > 0,
        ), -5, 5)


@dataclass(frozen=True, slots=True)
class TrainingRows:
    origins: NDArray[np.int64]
    assets: NDArray[np.int64]
    values: Array
    labels: Array
    weights: Array


def monthly_fits(closes: pd.DatetimeIndex) -> dict[int, pd.Timestamp]:
    """Map monthly fit timestamps to their first strictly later completed close.

    This is the conservative activation lag in clarification7. Training labels
    still mature before the original fit timestamp, not the activation close.
    """
    if not len(closes):
        return {}
    months = pd.date_range(
        closes[0].normalize().replace(day=1), closes[-1].normalize(), freq="MS",
    )
    result: dict[int, pd.Timestamp] = {}
    for month in months:
        decision = month + pd.Timedelta(days=max(0, 7 - month.weekday()) if month.weekday() >= 5 else 0)
        decision += pd.Timedelta(hours=9)
        position = int(closes.searchsorted(decision, side="right"))
        if 0 < position < len(closes):
            result[position] = decision
    return result


def weekly_origins(closes: pd.DatetimeIndex) -> NDArray[np.int64]:
    """Last observed US session each week, including exchange holiday weeks."""
    dates = closes.tz_convert("America/New_York").tz_localize(None)
    weeks = dates.to_period("W-FRI").to_numpy()
    return np.flatnonzero(np.r_[weeks[1:] != weeks[:-1], True]).astype(np.int64)


def training_rows(
    features: FeaturePanel, valid: Mask, origins: NDArray[np.int64],
) -> TrainingRows | None:
    """Use the latest520 usable origins and equal total objective weight each."""
    selected = origins[valid[origins].any(axis=1)][-MAX_ORIGINS:]
    if len(selected) < MIN_ORIGINS:
        return None
    row, asset = np.nonzero(valid[selected])
    times = selected[row]
    counts = np.bincount(row, minlength=len(selected))
    weights = 1.0 / (len(selected) * counts[row])
    return TrainingRows(
        times, asset.astype(np.int64), features.values[times, asset],
        features.forward_return[times, asset], weights,
    )


def mature_origins(
    bundle: AdaptiveMarketBundle, features: FeaturePanel, fit_at: pd.Timestamp,
) -> NDArray[np.int64]:
    origins = weekly_origins(bundle.native.closes)
    ends = features.label_end_position[origins]
    valid = (ends == origins + 22) & (ends < len(bundle.native.closes))
    selected, ends = origins[valid], ends[valid]
    return selected[bundle.native.closes[ends] < fit_at]


def correlation_covariance(covariance: Array, variances: Array) -> Array:
    """Keep common shrunk correlation but replace all marginal variances."""
    diagonal = np.diag(covariance)
    correlation = covariance / np.sqrt(np.outer(diagonal, diagonal))
    return finite(correlation * np.sqrt(np.outer(variances, variances)), "risk_forecast")


def complete_history(values: Array, length: int) -> Mask:
    """Finite contiguous windows, without compressing the exchange calendar."""
    prefix = np.vstack((np.zeros((1, values.shape[1]), dtype=np.int64),
                        np.cumsum(np.isfinite(values), axis=0)))
    result = np.zeros(values.shape, dtype=np.bool_)
    if len(values) >= length:
        result[length - 1:] = prefix[length:] - prefix[:-length] == length
    return result


def validate_bundle(bundle: AdaptiveMarketBundle, features: FeaturePanel) -> None:
    """Validate axes and observable numeric faults, never demand future ETFs."""
    shape = (len(bundle.native.closes), len(ASSETS))
    if (
        bundle.native.tickers != ASSETS or bundle.learning_usd.shape != shape
        or bundle.learning_krw.shape != shape or features.values.shape != (*shape, 13)
        or features.forward_return.shape != shape or features.forward_downside.shape != shape
        or features.forward_drawdown.shape != shape or features.label_end_position.shape != (shape[0],)
        or not bundle.native.closes.is_monotonic_increasing or bundle.native.closes.has_duplicates
    ):
        raise AdaptiveNumericalError("prediction_schema", "misaligned market or feature axes")
    # Declared core proxies can bridge the actual IPO's undefined raw return.
    # Without an observed bridge the first listing-day return may remain NaN.
    for j in range(len(ASSETS)):
        listed = np.flatnonzero(bundle.actual_mask[:, j])
        for values in (bundle.learning_usd[:, j], bundle.learning_krw[:, j]):
            seen = np.flatnonzero(np.isfinite(values))
            if not len(seen):
                if len(listed) > 1 or np.isinf(values).any():
                    raise AdaptiveNumericalError("prediction_history", f"missing listed returns: {ASSETS[j]}")
                continue
            required = np.arange(len(values)) >= seen[0]
            if len(listed):
                required[listed[0]] = False
            if not np.isfinite(values[required]).all() or (values[required] <= -1).any():
                raise AdaptiveNumericalError("prediction_history", f"invalid registered returns: {ASSETS[j]}")
    usd, krw = bundle.learning_usd, bundle.learning_krw
    spy = ASSETS.index("SPY")
    expected_features = (
        complete_history(usd, 252)
        & complete_history(usd[:, spy:spy + 1], 126)
        & complete_history(krw[:, spy:spy + 1], 63)
    )
    finite(features.values[expected_features], "prediction_features")
    count = max(0, shape[0] - 22)
    expected_ends = np.r_[np.arange(count) + 22, np.full(shape[0] - count, -1)]
    if not np.array_equal(features.label_end_position, expected_ends):
        raise AdaptiveNumericalError("prediction_labels", "expected entry s+1 and final label s+22")
    expected_labels = complete_history(krw, 21)[22:]
    for labels in (features.forward_return, features.forward_downside, features.forward_drawdown):
        finite(labels[:count][expected_labels], "prediction_labels")


def top_three(indices: tuple[int, ...], scores: Array) -> Array:
    finite(scores, "ranking")
    order = sorted(range(len(indices)), key=lambda i: (-float(scores[i]), ASSETS[indices[i]]))
    target = np.zeros(len(ASSETS) + 1)
    target[[indices[i] for i in order[:3]]] = 1 / 3
    return target
