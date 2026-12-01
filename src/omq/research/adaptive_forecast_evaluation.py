"""Descriptive predictive diagnostics on matched, mature out-of-sample labels."""

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_prediction_quantiles import PROBABILITIES
from omq.research.adaptive_signal_io import cache_status, load_signals
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array


def moment_scores(predicted: Array, realized: Array) -> tuple[float, float, int]:
    """Never repair a nonpositive QLIKE forecast by adding an unregistered floor."""
    invalid = int(np.count_nonzero(predicted <= 0))
    mse = float(np.mean((predicted - realized) ** 2))
    qlike = float(np.mean(np.log(predicted) + realized / predicted)) if invalid == 0 else float("nan")
    return mse, qlike, invalid


def rank_ic(predicted: Array, realized: Array) -> float:
    left, right = cast(Array, rankdata(predicted)), cast(Array, rankdata(realized))
    if left.std() == 0 or right.std() == 0:
        return float("nan")
    return cast(Array, np.corrcoef(left, right)).item((0, 1))


def forecast_diagnostics(
    bundle: AdaptiveMarketBundle, features: FeaturePanel, directory: Path, fingerprint: str,
) -> pd.DataFrame:
    closes = bundle.native.closes
    years = closes.tz_convert("America/New_York").year.to_numpy(dtype=np.int64)
    ends = features.label_end_position
    label_years = years[np.maximum(ends, 0)]
    eligible21 = (ends >= 0) & (label_years >= 2000) & (label_years <= 2025)
    one_day = np.full_like(bundle.learning_krw, np.nan)
    one_day[:-1] = bundle.learning_krw[1:]
    next_year = np.concatenate((years[1:], np.array([9999], dtype=np.int64)))
    eligible1 = (next_year >= 2000) & (next_year <= 2025)
    records: list[dict[str, str | float | int]] = []
    for model in ("P01", "P02", "P03", "P04", "P06", "P14"):
        before = len(records)
        if cache_status(directory, model, fingerprint) != "complete":
            records.append({"model": model, "status": "preparation_unavailable", "observations": 0})
            continue
        pair = load_signals(directory, model, fingerprint)
        if model == "P14":
            # The paired P02 control weights do not supply a new marginal bound.
            signal = pair[0]
            lower = signal.forecasts["lower_bound"]
            for j, ticker in enumerate(ASSETS):
                valid = eligible21 & signal.ready & np.isfinite(lower[:, j]) & np.isfinite(features.forward_return[:, j])
                if not valid.any():
                    continue
                records.append({
                    "model": model, "asset": ticker, "metric": "marginal_lower_bound_exceedance",
                    "status": "observed_descriptive_not_joint_coverage", "observations": int(valid.sum()),
                    "value": float(np.mean(features.forward_return[valid, j] < lower[valid, j])),
                    "mean_calibration_count": float(signal.forecasts["calibration_count"][valid, j].mean()),
                })
            if len(records) == before:
                records.append({"model": model, "status": "no_mature_bound_support", "observations": 0})
            continue
        if model == "P04":
            target = features.forward_return - 2 * features.forward_drawdown
            ranks: list[list[float]] = [[], []]
            gains: list[list[float]] = [[], []]
            pair_losses: list[float] = []
            eligible_dates = 0
            for t in np.flatnonzero(eligible21 & pair[0].ready & pair[1].ready):
                scores = [cast(Array, signal.forecasts["ranking_score"][t]) for signal in pair]
                valid = np.isfinite(cast(Array, target[t])) & np.isfinite(scores[0]) & np.isfinite(scores[1])
                if valid.sum() < 3:
                    continue
                eligible_dates += 1
                truth = target[t, valid]
                names = np.asarray(ASSETS, dtype=np.str_)[valid]
                for arm in range(2):
                    forecast = scores[arm][valid]
                    correlation = rank_ic(forecast, truth)
                    if np.isfinite(correlation):
                        ranks[arm].append(correlation)
                    selected = sorted(range(len(truth)), key=lambda j: (-forecast.item(j), str(names.item(j))))[:3]
                    gains[arm].append(float(truth[selected].mean() - truth.mean()))
                left, right = np.triu_indices(len(truth), k=1)
                logits = scores[0][valid][left] - scores[0][valid][right]
                response = np.full(len(left), .5, dtype=np.float64)
                response[truth[left] > truth[right]] = 1.
                response[truth[left] < truth[right]] = 0.
                pair_losses.append(float(np.mean(np.logaddexp(0, logits) - response * logits)))
            for arm, signal in enumerate(pair):
                records.append({
                    "model": signal.name, "asset": "available_A", "metric": "utility_rank_spearman",
                    "status": "descriptive_overlapping_labels" if ranks[arm] else "no_defined_rank_support",
                    "observations": len(ranks[arm]),
                    "eligible_origins": eligible_dates, "undefined_rank_origins": eligible_dates - len(ranks[arm]),
                    "value": float(np.mean(ranks[arm])) if ranks[arm] else float("nan"),
                })
                records.append({
                    "model": signal.name, "asset": "available_A", "metric": "chosen_minus_universe_utility",
                    "status": "descriptive_overlapping_labels", "observations": len(gains[arm]),
                    "value": float(np.mean(gains[arm])) if gains[arm] else float("nan"),
                })
            # Only the fitted P04 score differences are registered log odds.
            # The control ranks mean utility; it supplies no probability forecast.
            records.append({
                "model": "P04", "asset": "available_A", "metric": "origin_mean_pair_log_loss",
                "status": "descriptive_overlapping_labels", "observations": len(pair_losses),
                "value": float(np.mean(pair_losses)) if pair_losses else float("nan"),
            })
            continue
        if model == "P01":
            target = features.forward_return - features.forward_return[:, ASSETS.index("SPY"):ASSETS.index("SPY") + 1]
            ranks = [[], []]
            eligible_dates = 0
            for t in np.flatnonzero(eligible21 & pair[0].ready & pair[1].ready):
                scores = [cast(Array, signal.forecasts["residual_mean"][t]) for signal in pair]
                valid = np.isfinite(cast(Array, target[t])) & np.isfinite(scores[0]) & np.isfinite(scores[1])
                valid[ASSETS.index("SPY")] = False
                if valid.sum() < 2:
                    continue
                eligible_dates += 1
                for arm in range(2):
                    correlation = rank_ic(scores[arm][valid], target[t, valid])
                    if np.isfinite(correlation):
                        ranks[arm].append(correlation)
            for arm, signal in enumerate(pair):
                records.append({
                    "model": signal.name, "asset": "available_A_without_SPY",
                    "metric": "relative_return_rank_spearman",
                    "status": "descriptive_overlapping_labels" if ranks[arm] else "no_defined_rank_support",
                    "observations": len(ranks[arm]), "eligible_origins": eligible_dates,
                    "undefined_rank_origins": eligible_dates - len(ranks[arm]),
                    "value": float(np.mean(ranks[arm])) if ranks[arm] else float("nan"),
                })
        keys = {
            "P01": ("residual_mean",), "P02": ("quantiles",),
            "P03": ("downside_mean",), "P06": ("variance1", "variance21"),
        }[model]
        for key in keys:
            forecasts = [signal.forecasts[key] for signal in pair]
            if key == "residual_mean":
                target = features.forward_return - features.forward_return[:, ASSETS.index("SPY"):ASSETS.index("SPY") + 1]
            elif key == "downside_mean":
                target = features.forward_downside
            elif key == "variance1":
                target = one_day ** 2
            elif key == "variance21":
                target = features.forward_return ** 2
            else:
                target = features.forward_return
            eligible = eligible1 if key == "variance1" else eligible21
            for j, ticker in enumerate(ASSETS):
                if model == "P01" and ticker == "SPY":
                    continue
                finite_forecasts = [
                    np.isfinite(forecast[:, j]).all(axis=1) if model == "P02" else np.isfinite(forecast[:, j])
                    for forecast in forecasts
                ]
                valid = eligible & pair[0].ready & pair[1].ready & np.isfinite(target[:, j]) & finite_forecasts[0] & finite_forecasts[1]
                if not valid.any():
                    continue
                for arm, signal in enumerate(pair):
                    common: dict[str, str | float | int] = {
                        "model": signal.name, "asset": ticker, "observations": int(valid.sum()),
                        "status": "paired_descriptive_overlapping_labels",
                        "failed_fit_origins": int(np.count_nonzero(signal.forecasts.get("fit_failure", np.zeros(len(closes)))[eligible])),
                    }
                    if model == "P02":
                        for level, probability in enumerate(cast(list[float], PROBABILITIES.tolist())):
                            difference = target[valid, j] - forecasts[arm][valid, j, level]
                            records.append({
                                **common, "metric": "pinball", "probability": float(probability),
                                "value": float(np.maximum(probability * difference, (probability - 1) * difference).mean()),
                            })
                            records.append({
                                **common, "metric": "quantile_coverage", "probability": float(probability),
                                "value": float(np.mean(difference <= 0)),
                            })
                        records.append({
                            **common, "metric": "raw_quantile_crossing_fraction",
                            "value": float(signal.forecasts["crossing"][valid, j].mean()),
                        })
                    elif key == "residual_mean":
                        records.append({
                            **common, "metric": "relative_return_mse",
                            "value": float(np.mean((forecasts[arm][valid, j] - target[valid, j]) ** 2)),
                        })
                    else:
                        mse, qlike, invalid = moment_scores(forecasts[arm][valid, j], target[valid, j])
                        records.append({**common, "metric": f"{key}_mse", "value": mse})
                        records.append({
                            **common, "metric": f"{key}_qlike", "value": qlike,
                            "nonpositive_forecasts": invalid,
                            "status": "undefined_qlike_domain" if invalid else common["status"],
                        })
        if len(records) == before:
            records.append({"model": model, "status": "no_paired_mature_forecasts", "observations": 0})
    return pd.DataFrame(records)
