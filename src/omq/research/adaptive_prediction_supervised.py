"""Annual P01/P02/P04 fits shared by every account and decision cadence."""

from dataclasses import replace
from typing import Literal, assert_never

import numpy as np

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_math import common_moments, mean_variance_target
from omq.research.adaptive_prediction_common import (
    complete_history, mature_origins, monthly_fits, top_three, training_rows,
)
from omq.research.adaptive_prediction_quantiles import (
    SKLEARN_VERSION, QuantileModel, fit_quantiles, quantile_moments,
)
from omq.research.adaptive_prediction_regression import (
    RankingModel, ResidualModel, fit_ranking, fit_residual,
)
from omq.research.adaptive_types import (
    ASSETS, GLOBAL, AdaptiveMarketBundle, Array, ModelFitAudit, PreparedSignals,
)

type SupervisedID = Literal["P01", "P02", "P04"]


def prepare_supervised(
    bundle: AdaptiveMarketBundle, features: FeaturePanel, model: SupervisedID,
) -> tuple[PreparedSignals, PreparedSignals]:
    closes = bundle.native.closes
    n, k = len(closes), len(ASSETS)
    weights = [np.full((n, k + 1), np.nan) for _ in range(2)]
    forecasts: list[dict[str, Array]] = [{}, {}]
    ready = np.zeros(n, dtype=np.bool_)
    match model:
        case "P01":
            key = "residual_mean"
        case "P02":
            key = "quantiles"
        case "P04":
            key = "ranking_score"
        case unreachable:
            assert_never(unreachable)
    for forecast in forecasts:
        forecast[key] = np.full((n, k, 5) if model == "P02" else (n, k), np.nan)
        if model == "P02":
            forecast["raw_quantiles"] = np.full((n, k, 5), np.nan)
            forecast["crossing"] = np.full((n, k), np.nan)
    allowed = np.array([name in GLOBAL for name in ASSETS])
    valid = np.isfinite(features.values).all(axis=2) & np.isfinite(features.forward_return) & allowed
    valid &= complete_history(bundle.learning_krw, 252)
    valid &= np.isfinite(features.forward_drawdown) if model == "P04" else True
    # Fitting pools available rows; the minimum3 A rule gates allocation.
    if model == "P04":
        valid[valid.sum(axis=1) < 2] = False
    spy = ASSETS.index("SPY")
    labels = features.forward_return
    if model == "P01":
        valid &= np.isfinite(labels[:, spy:spy + 1])
        valid[:, spy] = False
        labels = labels - labels[:, spy:spy + 1]
    if model == "P04":
        labels = labels - 2 * features.forward_drawdown
    labeled = replace(features, forward_return=labels)
    schedule = monthly_fits(closes)
    fitted: ResidualModel | QuantileModel | RankingModel | None = None
    audits: list[ModelFitAudit] = []
    control_audits: list[ModelFitAudit] = []
    for t in range(n):
        fit_at = schedule.get(t)
        if fit_at is not None and (fitted is None or fit_at.month == 1):
            rows = training_rows(labeled, valid, mature_origins(bundle, features, fit_at))
            if rows is not None:
                match model:
                    case "P01":
                        fitted = fit_residual(rows)
                    case "P02":
                        fitted = fit_quantiles(rows)
                    case "P04":
                        fitted = fit_ranking(rows)
                    case unreachable:
                        assert_never(unreachable)
                absent = ",".join(name for name in GLOBAL if ASSETS.index(name) not in rows.assets)
                detail = f"transfer_without_asset_rows={absent}; F13; unweighted_transform"
                if model == "P02":
                    detail += f"; sklearn={SKLEARN_VERSION}; empirical_inverse_cdf; HGB_weight_mean=1"
                audit = ModelFitAudit(
                    model, fit_at, closes[int(rows.origins.min())],
                    closes[int(features.label_end_position[rows.origins].max())],
                    len(np.unique(rows.origins)), len(rows.origins), detail,
                )
                audits.append(audit)
                control_audits.append(replace(audit, model=f"C_{model}"))
        if fitted is None:
            continue
        moments = common_moments(bundle, t, GLOBAL)
        indices = moments.indices
        if len(indices) < 3:
            continue
        selected = list(indices)
        values = features.values[t, selected]
        covariance = 21 * moments.covariance_daily
        match fitted:
            case ResidualModel():
                residual = fitted.predict(values, indices)
                historical_spy = float(np.clip(
                    0.5 * 21 * bundle.learning_krw[t - 251:t + 1, spy].mean(), -0.2, 0.2,
                ))
                predictions = (residual, np.zeros(len(indices)))
                for arm, prediction in enumerate(predictions):
                    forecasts[arm][key][t, selected] = prediction
                    weights[arm][t] = mean_variance_target(
                        indices, np.clip(historical_spy + prediction, -0.2, 0.2), covariance,
                    )
            case QuantileModel():
                predictions = (fitted.predict(values, indices), fitted.unconditional[selected])
                for arm, raw in enumerate(predictions):
                    forecasts[arm]["raw_quantiles"][t, selected] = raw
                    forecasts[arm][key][t, selected] = np.sort(raw, axis=1)
                    forecasts[arm]["crossing"][t, selected] = (np.diff(raw, axis=1) < 0).any(axis=1)
                    mean, risk = quantile_moments(raw, covariance)
                    weights[arm][t] = mean_variance_target(indices, mean, risk)
            case RankingModel():
                predictions = (fitted.predict(values), fitted.mean_utility[selected])
                for arm, prediction in enumerate(predictions):
                    forecasts[arm][key][t, selected] = prediction
                    weights[arm][t] = top_three(indices, prediction)
            case unreachable:
                assert_never(unreachable)
        ready[t] = True
    return (
        PreparedSignals(model, weights[0], np.ones(n, dtype=np.bool_), ready, forecasts[0], tuple(audits)),
        PreparedSignals(f"C_{model}", weights[1], np.ones(n, dtype=np.bool_), ready.copy(), forecasts[1], tuple(control_audits)),
    )
