"""Numeric definitions for registered risk-budget reporting, not trading rules."""

from dataclasses import dataclass
from typing import Final, override

import numpy as np

from omq.research.adaptive_allocation_utility import path_drawdown
from omq.research.adaptive_math import EQUITY, fractional_es_loss
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array

TOLERANCE: Final = 1e-10
P20_NAMES: Final = ("QQQ", "GLD", "IEF", "BIL")


@dataclass(slots=True)
class RiskDiagnosticError(RuntimeError):
    """Artifact contradiction; exception tracebacks require mutable state."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def security_loss(weights: Array, lower_bound: Array) -> float | None:
    """P14 weighted marginal loss without evaluating zero times missing."""
    active = np.abs(weights) > TOLERANCE
    if not active.any():
        return 0.0
    if not np.isfinite(lower_bound[active]).all():
        return None
    return max(0.0, -float(weights[active] @ lower_bound[active]))


def equity_equivalent(weights: Array) -> float:
    equity = [ASSETS.index(name) for name in ASSETS if name in EQUITY]
    qld = ASSETS.index("QLD")
    return float(weights[equity].sum() + 2 * weights.item(qld))


def budget_ratio(value: float, budget: float) -> float:
    """Return zero for the obeyed zero-budget corner, infinity for a breach."""
    if budget > TOLERANCE:
        return value / budget
    return 0.0 if value <= TOLERANCE else float("inf")


def wealth_floor(returns: Array) -> tuple[int, float, Array]:
    """Reconstruct P17 unitized W/H, retaining initial wealth one."""
    wealth = np.concatenate((np.ones(1), np.cumprod(1 + returns)))
    ratio = wealth / np.maximum.accumulate(wealth)
    return int(np.sum(ratio < .80 - TOLERANCE)), float(ratio.min()), ratio


def fractional_worst(values: Array, probability: float = .10) -> float:
    """Mean upper-tail loss with fractional boundary mass."""
    return fractional_es_loss(-np.asarray(values, dtype=np.float64), probability)


def fixed_allocation_path_risk(history: Array, weights: Array) -> float:
    """P20 risk for 36 fixed-initial-allocation 21-session paths."""
    if history.shape[0] != 36 * 21 or history.shape[1] != len(weights):
        raise RiskDiagnosticError("P20 reconstruction requires a 756-by-sleeve history")
    paths = np.cumprod(1 + history.reshape(36, 21, len(weights)), axis=1)
    wealth = paths @ weights
    return fractional_worst(path_drawdown(wealth[:, :, None])[:, 0])


def fx_returns(bundle: AdaptiveMarketBundle, start: int, stop: int) -> Array:
    """Recover causal KRW/USD returns from paired learning returns."""
    spy = ASSETS.index("SPY")
    krw = bundle.learning_krw[start:stop, spy]
    usd = bundle.learning_usd[start:stop, spy]
    valid = np.isfinite(krw) & np.isfinite(usd) & (usd > -1)
    result = np.full(len(krw), np.nan)
    result[valid] = (1 + krw[valid]) / (1 + usd[valid]) - 1
    return result


def p20_risk(
    bundle: AdaptiveMarketBundle, origin: int, security_weights: Array,
    krw_cash_weight: float, usd_cash_weight: float,
) -> float | None:
    """Reconstruct P20 risk; cash currencies must remain separate from securities."""
    start = origin - 755
    if start < 0:
        return None
    columns: list[Array] = []
    weights: list[float] = []
    for name in P20_NAMES:
        weight = security_weights.item(ASSETS.index(name))
        if abs(weight) <= TOLERANCE:
            continue
        values = bundle.learning_krw[start:origin + 1, ASSETS.index(name)]
        if not np.isfinite(values).all():
            return None
        columns.append(values)
        weights.append(weight)
    if abs(usd_cash_weight) > TOLERANCE:
        fx = fx_returns(bundle, start, origin + 1)
        if not np.isfinite(fx).all():
            return None
        columns.append(fx)
        weights.append(usd_cash_weight)
    if abs(krw_cash_weight) > TOLERANCE:
        columns.append(np.zeros(756))
        weights.append(krw_cash_weight)
    if not columns:
        return 0.0
    return fixed_allocation_path_risk(np.column_stack(columns), np.asarray(weights))


def p20_budget(bundle: AdaptiveMarketBundle, origin: int) -> float | None:
    start = origin - 755
    if start < 0:
        return None
    spy = bundle.learning_krw[start:origin + 1, ASSETS.index("SPY")]
    if not np.isfinite(spy).all():
        return None
    return .90 * fixed_allocation_path_risk(spy[:, None], np.ones(1))


def normalized_basket_covariance(weights: Array, covariances: Array) -> float | None:
    """Covariance with the hedge sleeve normalized independently of its size."""
    active = weights > TOLERANCE
    if not active.any() or not np.isfinite(covariances[active]).all():
        return None
    normalized = weights[active] / weights[active].sum()
    return float(normalized @ covariances[active])
