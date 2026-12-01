"""Causal shared features and execution-aligned labels for adaptive models."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array


@dataclass(frozen=True, slots=True)
class FeaturePanel:
    """Feature row t is known at close t; label row t starts after close t+1."""

    values: Array
    forward_return: Array
    forward_downside: Array
    forward_drawdown: Array
    label_end_position: NDArray[np.int64]


def _rolling_sum(values: Array, length: int) -> Array:
    finite = np.isfinite(values)
    prefix = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(np.where(finite, values, 0), axis=0)))
    counts = np.vstack((np.zeros((1, values.shape[1]), dtype=np.int64), np.cumsum(finite, axis=0)))
    result = np.full_like(values, np.nan)
    if len(values) >= length:
        sums = prefix[length:] - prefix[:-length]
        valid = counts[length:] - counts[:-length] == length
        result[length - 1:] = np.where(valid, sums, np.nan)
    return result


def feature_panel(bundle: AdaptiveMarketBundle) -> FeaturePanel:
    """Build thirteen past-only predictors and precisely21 post-execution steps."""
    usd, krw = bundle.learning_usd, bundle.learning_krw
    log_usd = np.log1p(usd)
    feature = np.full((*usd.shape, 13), np.nan)
    horizons = (5, 21, 63, 126, 252)
    for column, horizon in enumerate(horizons):
        feature[:, :, column] = _rolling_sum(log_usd, horizon)
    for column, horizon in ((5, 21), (6, 63)):
        mean = _rolling_sum(usd, horizon) / horizon
        second = _rolling_sum(usd * usd, horizon) / horizon
        feature[:, :, column] = np.sqrt(np.maximum(second - mean * mean, 0))
    feature[:, :, 7] = np.sqrt(_rolling_sum(np.minimum(usd, 0) ** 2, 21) / 21)
    log_levels = np.cumsum(np.where(np.isfinite(log_usd), log_usd, 0), axis=0)
    if len(usd) >= 126:
        maxima = np.lib.stride_tricks.sliding_window_view(log_levels, 126, axis=0).max(axis=-1)
        feature[125:, :, 8] = np.expm1(log_levels[125:] - maxima)
    spy = ASSETS.index("SPY")
    feature[:, :, 9] = feature[:, :, 1] - feature[:, spy:spy + 1, 1]
    feature[:, :, 10] = feature[:, :, 3] - feature[:, spy:spy + 1, 3]
    # This recovers the shared learning FX return, not execution-price FX.
    log_fx = np.log1p(krw[:, spy:spy + 1]) - log_usd[:, spy:spy + 1]
    feature[:, :, 11] = _rolling_sum(log_fx, 21)
    feature[:, :, 12] = _rolling_sum(log_fx, 63)
    feature[~np.isfinite(feature[:, :, 4])] = np.nan

    forward = np.full_like(krw, np.nan)
    downside = np.full_like(krw, np.nan)
    drawdown = np.full_like(krw, np.nan)
    ends = np.full(len(krw), -1, dtype=np.int64)
    if len(krw) > 22:
        log_krw = np.log1p(krw)
        # Window s+2..s+22 excludes the return already earned by entry close s+1.
        windows = np.lib.stride_tricks.sliding_window_view(log_krw, 21, axis=0)[2:]
        valid = np.isfinite(windows).all(axis=-1)
        paths = np.cumsum(np.where(np.isfinite(windows), windows, 0), axis=-1)
        peaks = np.maximum.accumulate(np.maximum(paths, 0), axis=-1)
        count = len(windows)
        forward[:count] = np.where(valid, np.expm1(paths[:, :, -1]), np.nan)
        drawdown[:count] = np.where(valid, (-np.expm1(paths - peaks)).max(axis=-1), np.nan)
        simple = np.lib.stride_tricks.sliding_window_view(krw, 21, axis=0)[2:]
        downside[:count] = np.where(valid, np.mean(np.minimum(simple, 0) ** 2, axis=-1), np.nan)
        ends[:count] = np.arange(count, dtype=np.int64) + 22
    for array in (feature, forward, downside, drawdown, ends):
        array.setflags(write=False)
    return FeaturePanel(feature, forward, downside, drawdown, ends)
