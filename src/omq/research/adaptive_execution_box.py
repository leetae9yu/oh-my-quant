"""P21: exact minimum-L1 box projection, then covariance tie breaking."""

from itertools import product

import numpy as np
from scipy.optimize import minimize

from omq.engine.native_decisions import NativeAction, NativeBuyOnly, NativeHold, NativeSnapshot
from omq.research.adaptive_execution_common import ANCHOR, target_decision
from omq.research.adaptive_math import AdaptiveNumericalError, feasibility_guard
from omq.research.adaptive_types import ASSETS, GROWTH, Array


def minimum_l1_box(current: Array, target: Array, covariance: Array, halfwidth: Array) -> Array:
    """Project securities plus residual cash without trading back to the anchor.

    Clipping to the box and then restoring the simplex changes L1 by exactly
    abs(1-sum(clipped)); that gives the optimal distance, not a penalty surrogate.
    All 16 sign inequalities describe its exact L1 ball. The positive-definite
    security covariance makes the second-stage solution unique (including cash),
    so the final ticker tie break is vacuous.
    """
    lower = np.concatenate((np.maximum(0, target - halfwidth), [0.0]))
    upper = np.concatenate((np.minimum(1, target + halfwidth), [1.0]))
    clipped = np.clip(current, lower, upper)
    distance = float(np.abs(clipped - current).sum() + abs(1 - clipped.sum()))
    initial = clipped.copy()
    gap = 1 - float(initial.sum())
    room = upper - initial if gap > 0 else initial - lower
    if abs(gap) > 1e-14:
        initial += gap * room / room.sum()
    signs = np.array(tuple(product((-1.0, 1.0), repeat=4)))
    scale = max(float(np.max(np.diag(covariance))), 1e-10)
    risk = covariance / scale

    def objective(q: Array) -> float:
        delta = q[:3] - target
        return float(delta @ risk @ delta)

    def derivative(q: Array) -> Array:
        return np.concatenate((2 * risk @ (q[:3] - target), [0.0]))

    result = minimize(
        objective, initial, jac=derivative, method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints=(
            {"type": "eq", "fun": lambda q: q.sum() - 1,
             "jac": lambda q: np.ones(4)},
            {"type": "ineq", "fun": lambda q: distance + signs @ (current - q),
             "jac": lambda q: -signs},
        ),
        options={"maxiter": 500, "ftol": 1e-12},
    )
    q: Array = np.asarray(result.x, dtype=np.float64)
    if (
        not result.success or not np.isfinite(q).all()
        or abs(float(q.sum()) - 1) > 1e-8
        or np.any(q < lower - 1e-8) or np.any(q > upper + 1e-8)
        or abs(float(np.abs(q - current).sum()) - distance) > 1e-8
    ):
        raise AdaptiveNumericalError("P21_box", str(result.message))
    return q


def box_action(snapshot: NativeSnapshot, covariance: Array, unused: float) -> NativeAction:
    g = np.array([ANCHOR[t] for t in GROWTH])
    # Receivables are owned capital; pending sale cash belongs to the remainder.
    held = np.array([
        snapshot.security_weights[t]
        + snapshot.receivable_usd[t] * snapshot.fx_known_krw_per_usd / snapshot.nav_krw
        for t in GROWTH
    ])
    h = np.clip(np.cbrt(3 * 0.001 * 252 * np.diag(covariance) / 8), 0.005, 0.05)
    if np.all(held >= g - h) and np.all(held <= g + h):
        if unused > 1e-7:
            return NativeBuyOnly(ANCHOR, unused, dict(zip(GROWTH, g + h, strict=True)))
        return NativeHold()
    # Non-anchor holdings must go to zero. Their L1 sale is constant, while the
    # cash coordinate is actual residual capital, not relabeled SPY holdings.
    other = sum(w for t, w in snapshot.security_weights.items() if t not in GROWTH)
    current = np.concatenate((held, [max(0.0, 1 - float(held.sum()) - other)]))
    q = minimum_l1_box(current, g, covariance, h)
    full = np.zeros(len(ASSETS) + 1)
    full[[ASSETS.index(t) for t in GROWTH]] = q[:3]
    full[-1] = q[3]  # C-G has no cash sleeve; any remainder is native KRW.
    return target_decision(feasibility_guard(full))
