"""Frozen P07-P11/P13/P15/P16/P19/P20 nominal targets, never account execution.

Only requested output rows are marked computed. Online state and monthly fits
still consume every observed close. No unready row contains a tradable target.
"""

from typing import Literal, assert_never

import numpy as np
from numpy.typing import NDArray

from omq.research.adaptive_allocation_geometry import (
    allocation_indices, erc_weights, hierarchical_weights, sector_regression, sector_scores,
    simplex_quadratic,
)
from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_math import AdaptiveNumericalError, common_moments, expand_target
from omq.research.adaptive_prediction_common import monthly_fits
from omq.research.adaptive_types import (
    ASSETS, GLOBAL, SECTORS, AdaptiveMarketBundle, Array, ModelFitAudit, PreparedSignals,
)

AllocationModel = Literal["P07", "P08", "P09", "P10", "P11", "P13", "P15", "P16", "P19", "P20"]


def prepare_allocation_signals(
    bundle: AdaptiveMarketBundle, features: FeaturePanel, model: AllocationModel, *,
    positions: NDArray[np.int64] | None = None,
) -> tuple[PreparedSignals, PreparedSignals]:
    """Return (Pxx, C_Pxx), with [close,23 ETFs+KRW cash] nominal weights.

    FeaturePanel is accepted for the shared entry-point contract; these models
    use past market returns, never its forward labels. P19 QLD access mapping is
    deliberately left to the stateful account adapter.
    """
    n = len(bundle.learning_krw)
    computed = np.ones(n, dtype=np.bool_) if positions is None else np.zeros(n, dtype=np.bool_)
    if positions is not None:
        if positions.ndim != 1 or (positions < 0).any() or (positions >= n).any():
            raise AdaptiveNumericalError(model, "positions outside close axis")
        computed[positions] = True
    weights, control = (np.full((n, len(ASSETS) + 1), np.nan) for _ in range(2))
    ready = np.zeros(n, dtype=np.bool_)
    forecasts: dict[str, Array] = {}
    controls: dict[str, Array] = {}
    audits: list[ModelFitAudit] = []
    match model:
        case "P07" | "P09":
            scores, raw_scores, alphas, betas = (
                np.full((n, len(SECTORS)), np.nan) for _ in range(4)
            )
            forecasts.update(score=scores, alpha=alphas, beta=betas)
            controls["score"] = raw_scores
            active: tuple[Array, Array] | None = None
            fits = monthly_fits(bundle.native.closes)
            sector_idx = tuple(ASSETS.index(s) for s in SECTORS)
            names = (*SECTORS, "SPY", "BIL")
            for t in range(n):
                if t in fits and t >= 252:
                    # Fit on the last252 closes BEFORE the declared morning,
                    # then activate now, its first subsequent completed close.
                    if (
                        len(allocation_indices(bundle, t - 1, names, 252, usd=True)) == len(names)
                        and len(allocation_indices(bundle, t - 1, names, 252)) == len(names)
                    ):
                        active = sector_regression(
                            bundle.learning_usd[t - 252:t, ASSETS.index("SPY")],
                            bundle.learning_usd[t - 252:t, list(sector_idx)],
                        )
                        audits.append(ModelFitAudit(
                            model, fits[t], bundle.native.closes[t - 252],
                            bundle.native.closes[t - 1], 252, 252 * len(SECTORS),
                            "Monthly USD regression; unpenalized intercept; activate after fit.",
                        ))
                if len(allocation_indices(bundle, t, names, 252, usd=True)) != len(names):
                    continue
                if len(allocation_indices(bundle, t, names, 252)) != len(names):
                    continue
                market = bundle.learning_usd[t - 251:t + 1, ASSETS.index("SPY")]
                sectors = bundle.learning_usd[t - 251:t + 1, list(sector_idx)]
                if not computed[t] or active is None:
                    continue
                alpha, beta = active
                momentum, raw, reversal = sector_scores(market, sectors, alpha, beta)
                alphas[t], betas[t] = alpha, beta
                q, c = np.zeros(len(ASSETS) + 1), np.zeros(len(ASSETS) + 1)
                q[ASSETS.index("BIL")] = c[ASSETS.index("BIL")] = 0.2
                match model:
                    case "P07":
                        scores[t], raw_scores[t] = momentum, raw
                        for target, score in ((q, momentum), (c, raw)):
                            order = sorted(range(9), key=lambda j: (-score[j], SECTORS[j]))[:3]
                            target[[sector_idx[j] for j in order]] = 0.8 / 3
                    case "P09":
                        scores[t], raw_scores[t] = reversal, np.zeros(9)
                        sleeve = np.maximum(0, 1 / 9 + 0.1 * (reversal - reversal.mean()))
                        q[list(sector_idx)] = 0.8 * sleeve / sleeve.sum()
                        c[list(sector_idx)] = 0.8 / 9
                weights[t], control[t], ready[t] = q, c, True
        case "P08":
            trend = np.full((n, len(ASSETS)), np.nan)
            forecasts["trend_fraction"] = trend
            for t in map(int, np.flatnonzero(computed)):
                indices = allocation_indices(bundle, t, GLOBAL, 252, usd=True)
                krw = allocation_indices(bundle, t, GLOBAL, 252)
                indices = tuple(j for j in indices if j in krw)
                if len(indices) < 3 or not allocation_indices(bundle, t, ("BIL",), 252):
                    continue
                history = bundle.learning_usd[t - 251:t + 1, list(indices)]
                log = np.log1p(history)
                log_sd = log[-63:].std(axis=0)
                b = np.mean([
                    np.clip(log[-h:].sum(axis=0) / np.maximum(log_sd * np.sqrt(h), .0001) / 2, 0, 1)
                    for h in (21, 63, 126, 252)
                ], axis=0)
                a = 1 / np.maximum(history[-63:].std(axis=0), .0001)
                a /= a.sum()
                for target, fraction in ((weights, b), (control, np.full(len(indices), .5))):
                    target[t] = 0
                    target[t, list(indices)] = a * fraction
                    target[t, ASSETS.index("BIL")] = 1 - float((a * fraction).sum())
                trend[t, list(indices)], ready[t] = b, True
        case "P10":
            for t in map(int, np.flatnonzero(computed)):
                indices = allocation_indices(bundle, t, GLOBAL, 252)
                if len(indices) < 3:
                    continue
                moments = common_moments(bundle, t, tuple(ASSETS[j] for j in indices))
                covariance = moments.covariance_daily
                weights[t] = expand_target(indices, np.r_[hierarchical_weights(
                    covariance, tuple(ASSETS[j] for j in indices),
                ), 0])
                control[t] = expand_target(indices, np.r_[erc_weights(covariance), 0])
                ready[t] = True
        case "P11":
            names = ("QQQ", "GLD", "IEF", "TLT", "BIL")
            unconditional, tail_cov = (np.full((n, 5, 5), np.nan) for _ in range(2))
            forecasts.update(unconditional_covariance=unconditional, tail_covariance=tail_cov)
            controls.update(unconditional_covariance=unconditional, tail_covariance=tail_cov)
            for t in map(int, np.flatnonzero(computed)):
                indices = allocation_indices(bundle, t, names, 504)
                if ASSETS.index("QQQ") not in indices or len(indices) < 3:
                    continue
                start = t - 503
                while start > max(0, t - 755) and np.isfinite(
                    bundle.learning_krw[start - 1, list(indices)]
                ).all():
                    start -= 1
                history = bundle.learning_krw[start:t + 1, list(indices)]
                order = np.argsort(history[:, 0], kind="stable")[:int(np.ceil(.1 * len(history)))]
                tail = history[order]
                covariance = tail[:, 1:].T @ tail[:, 1:] / len(tail) + .0001 * np.eye(len(indices) - 1)
                linear = 1.2 * np.mean(tail[:, :1] * tail[:, 1:], axis=0)
                hedge = simplex_quadratic(covariance, linear, .4)
                weights[t] = expand_target(indices, np.r_[.6, hedge, 0])
                control[t] = expand_target(indices, np.r_[.6, np.full(len(hedge), .4 / len(hedge)), 0])
                slots = [names.index(ASSETS[j]) for j in indices]
                unconditional[t][np.ix_(slots, slots)] = np.cov(history, rowvar=False, ddof=0)
                tail_cov[t][np.ix_(slots, slots)] = np.cov(tail, rowvar=False, ddof=0)
                ready[t] = True
        case "P13" | "P16":
            from omq.research.adaptive_allocation_online import prepare_online
            return prepare_online(bundle, model, computed)
        case "P15" | "P19" | "P20":
            from omq.research.adaptive_allocation_utility import prepare_utility
            return prepare_utility(bundle, model, computed)
        case unreachable:
            assert_never(unreachable)
    return (
        PreparedSignals(model, weights, computed, ready, forecasts, tuple(audits)),
        PreparedSignals(f"C_{model}", control, computed.copy(), ready.copy(), controls, tuple(audits)),
    )
