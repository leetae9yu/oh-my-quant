"""P12 and P14 combine archived predictions, never fitted-sample outcomes."""

from collections import deque
from math import ceil
from typing import cast

import numpy as np

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_math import AdaptiveNumericalError, feasibility_guard
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array, PreparedSignals


def expert_step(holdings: Array, pending: Array, returns: Array) -> tuple[Array, Array]:
    """Mark old holdings, then execute yesterday's signal and debit both sides."""
    relevant = np.any(holdings[:, :-1] > 0, axis=0)
    if not np.isfinite(returns[relevant]).all():
        raise AdaptiveNumericalError("P12", "unknown return on an owned virtual sleeve")
    safe = np.where(relevant, returns, 0)
    growth = np.concatenate((1 + safe, np.ones(1)))
    marked: Array = holdings * growth[None, :]
    gross: Array = marked.sum(axis=1)
    if (gross <= 0).any():
        raise AdaptiveNumericalError("P12", "nonpositive expert wealth")
    drift: Array = marked / gross[:, None]
    difference: Array = pending[:, :-1] - drift[:, :-1]
    fees: Array = .001 * np.abs(difference).sum(axis=1)
    return gross * (1 - fees) - 1, pending.copy()


def prepare_expert_signals(
    bundle: AdaptiveMarketBundle, experts: tuple[PreparedSignals, ...],
) -> tuple[PreparedSignals, PreparedSignals]:
    if tuple(expert.name for expert in experts) != ("P01", "P08", "P13", "P19"):
        raise AdaptiveNumericalError("P12", "expected the four preregistered experts in order")
    if any(not expert.computed.all() for expert in experts):
        raise AdaptiveNumericalError("P12", "uncomputed expert date is not warmup")
    n, k = len(bundle.native.closes), len(ASSETS) + 1
    targets = [np.full((n, k), np.nan) for _ in range(2)]
    ready = np.zeros(n, dtype=np.bool_)
    mixture = np.full((n, 4), np.nan)
    net = np.full((n, 4), np.nan)
    history: deque[Array] = deque(maxlen=252)
    holdings = np.zeros((4, k))
    holdings[:, -1] = 1
    pending: Array | None = None
    for t in range(n):
        if not all(expert.ready[t] for expert in experts):
            history.clear()
            holdings[:] = 0
            holdings[:, -1] = 1
            pending = None
            continue
        current = np.stack([expert.weights[t] for expert in experts])
        if pending is not None:
            returns = cast(Array, np.take(bundle.learning_usd, t, axis=0))
            earned, holdings = expert_step(holdings, pending, returns)
            net[t] = earned
            log_earned: Array = np.log1p(earned)
            history.append(np.clip(log_earned, -.10, .10))
        pending = current
        if len(history) < 126:
            continue
        scores = np.sum(np.stack(tuple(history)), axis=0)
        probability = np.exp(scores - scores.max())
        mixture[t] = .02 + .92 * probability / probability.sum()
        probabilities = cast(Array, np.take(mixture, t, axis=0))
        combined = probabilities @ current
        targets[0][t] = feasibility_guard(combined)
        targets[1][t] = feasibility_guard(current.mean(axis=0))
        ready[t] = True
    computed = np.ones(n, dtype=np.bool_)
    return (
        PreparedSignals("P12", targets[0], computed, ready, {"expert_weights": mixture, "expert_returns": net}),
        PreparedSignals("C_P12", targets[1], computed.copy(), ready.copy(), {"expert_returns": net.copy()}),
    )


def prepare_quantile_feedback(
    bundle: AdaptiveMarketBundle, features: FeaturePanel, base: PreparedSignals,
) -> tuple[PreparedSignals, PreparedSignals]:
    if base.name != "P02" or not base.computed.all():
        raise AdaptiveNumericalError("P14", "complete prequential P02 forecasts required")
    quantiles: Array = base.forecasts["quantiles"][:, :, 0]
    n, k = len(bundle.native.closes), len(ASSETS) + 1
    targets = [np.full((n, k), np.nan) for _ in range(2)]
    ready = np.zeros(n, dtype=np.bool_)
    errors: list[deque[float]] = [deque(maxlen=126) for _ in ASSETS]
    counts, lower = np.zeros((n, k - 1)), np.full((n, k - 1), np.nan)
    scales = np.full(n, np.nan)
    mature_dates = 0
    for t in range(n):
        origin = t - 22
        if origin >= 0 and base.ready[origin] and features.label_end_position[origin] == t:
            mature_dates += 1
            for j in range(k - 1):
                value = quantiles.item((origin, j)) - features.forward_return.item((origin, j))
                if np.isfinite(value):
                    errors[j].append(float(value))
        for j, archive in enumerate(errors):
            counts[t, j] = len(archive)
            if len(archive) >= 63 and np.isfinite(quantiles.item((t, j))):
                rank = min(len(archive), ceil((len(archive) + 1) * .95)) - 1
                ordered: Array = np.sort(tuple(archive))
                lower[t, j] = quantiles.item((t, j)) - ordered.item(rank)
        if not base.ready[t] or mature_dates < 63:
            continue
        held = base.weights[t, :-1] > 0
        if not np.isfinite(lower[t, held]).all():
            continue
        loss = max(0.0, -float(base.weights[t, :-1][held] @ lower[t, held]))
        scale = min(1.0, .02 / loss) if loss else 1.0
        scales[t] = scale
        base_target = cast(Array, np.take(base.weights, t, axis=0))
        proposed = scale * base_target
        proposed[-1] += 1 - scale
        targets[0][t], targets[1][t] = feasibility_guard(proposed), base.weights[t]
        ready[t] = True
    computed = np.ones(n, dtype=np.bool_)
    return (
        PreparedSignals("P14", targets[0], computed, ready, {
            "lower_bound": lower, "calibration_count": counts, "exposure_scale": scales,
        }, base.fit_audits),
        PreparedSignals("C_P14", targets[1], computed.copy(), ready.copy(), {}, base.fit_audits),
    )
