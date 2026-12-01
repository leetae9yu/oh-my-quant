"""Daily P03/P06 state and annual fitting on the declared three-asset core."""

from typing import Literal, assert_never

import numpy as np

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_math import AdaptiveNumericalError, common_moments, eligible_indices, mean_variance_target
from omq.research.adaptive_prediction_common import (
    correlation_covariance, finite, mature_origins, monthly_fits,
)
from omq.research.adaptive_prediction_downside import DownsideModel, fit_downside, har_features
from omq.research.adaptive_prediction_garch import GJRParameters, fit_gjr
from omq.research.adaptive_types import (
    ASSETS, GROWTH, AdaptiveMarketBundle, Array, ModelFitAudit, PreparedSignals,
)


def prepare_risk(
    bundle: AdaptiveMarketBundle, features: FeaturePanel, model: Literal["P03", "P06"],
) -> tuple[PreparedSignals, PreparedSignals]:
    n, k = bundle.learning_krw.shape
    closes = bundle.native.closes
    indices = tuple(ASSETS.index(name) for name in GROWTH)
    selected = list(indices)
    weights = [np.full((n, k + 1), np.nan) for _ in range(2)]
    forecasts: list[dict[str, Array]] = [{}, {}]
    keys = ("downside_mean",) if model == "P03" else ("variance1", "variance21")
    for forecast in forecasts:
        for key in keys:
            forecast[key] = np.full((n, k), np.nan)
        if model == "P06":
            forecast["fit_failure"] = np.zeros(n)
    ready = [np.zeros(n, dtype=np.bool_) for _ in range(2)]
    audits: list[list[ModelFitAudit]] = [[], []]
    schedule = monthly_fits(closes)
    har = har_features(bundle.learning_krw[:, selected]) if model == "P03" else np.empty((0, 0, 0))
    downside_models: list[DownsideModel] = []
    parameters: list[list[GJRParameters]] = [[], []]
    next_variance = np.full((2, 3), np.nan)
    failed_arms = [False, False]
    failure_details = ["", ""]
    fitted = False
    for t in range(n):
        if model == "P06" and not np.isfinite(bundle.learning_krw[t, selected]).all():
            # The validated bundle permits only a leading gap or a first
            # actual-ETF close. Neither supplies a shock for a GJR update.
            if fitted:
                failed_arms = [True, True]
                for forecast in forecasts:
                    forecast["fit_failure"][t] = 1
            continue
        fit_at = schedule.get(t)
        fit_records: list[tuple[int, int, int, int, str]] = []
        if fit_at is not None and (not fitted or fit_at.month == 1):
            match model:
                case "P03":
                    origins = mature_origins(bundle, features, fit_at)
                    mask = (
                        np.isfinite(har[origins]).all(axis=(1, 2))
                        & np.isfinite(features.forward_downside[origins][:, selected]).all(axis=1)
                    )
                    origins = origins[mask][-520:]
                    if len(origins) >= 104:
                        downside_models = [
                            fit_downside(har[origins, j], features.forward_downside[origins, asset])
                            for j, asset in enumerate(indices)
                        ]
                        first, last = int(origins[0]), int(features.label_end_position[origins[-1]])
                        count, rows = len(origins), len(origins) * 3
                        fit_records.append((first, last, count, rows, "G"))
                case "P06":
                    known = int(closes.searchsorted(fit_at, side="left")) - 1
                    if len(eligible_indices(bundle, known, GROWTH, history=504)) == 3:
                        starts: list[int] = []
                        for asset in indices:
                            start = max(0, known - 1259)
                            missing = np.flatnonzero(~np.isfinite(bundle.learning_krw[start:known + 1, asset]))
                            if len(missing):
                                start += int(missing[-1]) + 1
                            starts.append(start)
                            fit_records.append((start, known, known - start + 1, known - start + 1, ASSETS[asset]))
                        for arm in range(2):
                            estimates: list[tuple[GJRParameters, float]] = []
                            failed_arms[arm] = False
                            failure_details[arm] = ""
                            for start, asset in zip(starts, indices, strict=True):
                                try:
                                    estimates.append(fit_gjr(
                                        bundle.learning_krw[start:known + 1, asset], symmetric=bool(arm),
                                    ))
                                except AdaptiveNumericalError as error:
                                    failed_arms[arm] = True
                                    failure_details[arm] = f"asset={ASSETS[asset]}; {error}"
                                    break
                            if failed_arms[arm]:
                                parameters[arm] = []
                                next_variance[arm] = np.nan
                            else:
                                parameters[arm] = [estimate[0] for estimate in estimates]
                                next_variance[arm] = [estimate[1] for estimate in estimates]
                case unreachable:
                    assert_never(unreachable)
            if fit_records:
                for arm in range(2):
                    for first, last, count, rows, asset_name in fit_records:
                        audits[arm].append(ModelFitAudit(
                            model if arm == 0 else f"C_{model}", fit_at, closes[first],
                            closes[last], count, rows,
                            f"asset={asset_name}; core learning proxies declared by bundle"
                            + ("; variance1=t+1; variance21=sum(t+2:t+22)" if model == "P06" else "; Ridge_sum_loss_alpha=.1; training_smearing")
                            + (f"; fit_failure: {failure_details[arm]}" if failed_arms[arm] else ""),
                        ))
                fitted = True
        if not fitted:
            continue
        if model == "P06":
            for arm in range(2):
                if failed_arms[arm]:
                    forecasts[arm]["fit_failure"][t] = 1
                    continue
                for j, asset in enumerate(indices):
                    next_variance[arm, j] = parameters[arm][j].update(
                        float(next_variance[arm, j]), float(bundle.learning_krw[t, asset]),
                    )
        moments = common_moments(bundle, t, GROWTH)
        if moments.indices != indices:
            continue
        match model:
            case "P03":
                predicted = np.array([
                    fitted_model.predict(har[t, j:j + 1])[0]
                    for j, fitted_model in enumerate(downside_models)
                ])
                historical = np.mean(np.minimum(bundle.learning_krw[t - 251:t + 1, selected], 0) ** 2, axis=0)
                for arm, downside in enumerate((predicted, historical)):
                    forecasts[arm]["downside_mean"][t, selected] = downside
                    covariance = correlation_covariance(moments.covariance_daily, 42 * downside)
                    weights[arm][t] = mean_variance_target(indices, moments.mean21, covariance)
                    ready[arm][t] = True
            case "P06":
                for arm in range(2):
                    if failed_arms[arm]:
                        continue
                    finite(next_variance[arm], "P06_update")
                    variance21 = np.array([
                        parameters[arm][j].holding_variance(float(next_variance[arm, j]))
                        for j in range(3)
                    ])
                    forecasts[arm]["variance1"][t, selected] = next_variance[arm]
                    forecasts[arm]["variance21"][t, selected] = variance21
                    covariance = correlation_covariance(moments.covariance_daily, variance21)
                    weights[arm][t] = mean_variance_target(indices, moments.mean21, covariance)
                    ready[arm][t] = True
            case unreachable:
                assert_never(unreachable)
    return (
        PreparedSignals(model, weights[0], np.ones(n, dtype=np.bool_), ready[0], forecasts[0], tuple(audits[0])),
        PreparedSignals(f"C_{model}", weights[1], np.ones(n, dtype=np.bool_), ready[1], forecasts[1], tuple(audits[1])),
    )
