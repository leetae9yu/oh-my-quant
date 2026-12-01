"""Preregistered additive and interaction crash-probability forecasts."""

from dataclasses import dataclass
from itertools import combinations
from typing import Final, Literal, assert_never

import numpy as np
import numpy.typing as npt
import pandas as pd

from omq.research.indicator_screen import hysteresis
from omq.research.joint_design import JointCrashContractError, fit_ridge

FEATURES: Final = (
    "vol_63",
    "dd_252",
    "mom_12_1",
    "trend_200",
    "term",
    "rate_shock",
    "sb_corr",
    "gold_trend",
)
MODEL_COLUMNS: Final = ("A0_additive", "A1_interactions", "trend")
type ModelName = Literal["A0_additive", "A1_interactions", "trend"]
type MonthlyWeights = dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class JointCrashSpec:
    """Fixed timing and regularization settings for hypothesis A."""

    first_forecast: pd.Period = pd.Period("1985-01", "M")
    last_forecast: pd.Period = pd.Period("2025-12", "M")
    lag_months: int = 4
    min_train: int = 120
    inner_months: int = 36
    fold_months: int = 12
    inner_min_train: int = 60
    candidates: tuple[float, ...] = (0.01, 0.1, 1.0)


DEFAULT_SPEC: Final = JointCrashSpec()


def design_matrix(indicators: pd.DataFrame, model: ModelName) -> pd.DataFrame:
    """Build the exact additive, hierarchical-interaction, or trend design."""
    missing = set(FEATURES).difference(indicators.columns)
    if missing:
        raise JointCrashContractError(f"Missing A indicators: {sorted(missing)}")
    main = indicators.loc[:, list(FEATURES)].astype(float)
    match model:
        case "A0_additive":
            return main
        case "A1_interactions":
            interaction = {
                f"{left}*{right}": main[left] * main[right]
                for left, right in combinations(FEATURES, 2)
            }
            return pd.concat([main, pd.DataFrame(interaction, index=main.index)], axis=1)
        case "trend":
            return main.loc[:, ["trend_200"]]
    assert_never(model)


def select_one_se(
    candidates: tuple[float, ...],
    fold_losses: npt.NDArray[np.float64],
) -> float:
    """Choose strongest regularization within one fold-SE of the best mean."""
    means = fold_losses.mean(axis=1)
    standard_errors = fold_losses.std(axis=1, ddof=1) / np.sqrt(fold_losses.shape[1])
    best = int(np.argmin(means))
    eligible = np.asarray(candidates)[means <= means[best] + standard_errors[best]]
    return float(eligible.min())


def nested_select_c(
    indicators: pd.DataFrame,
    event: pd.Series,
    cutoff: pd.Period,
    model: ModelName,
    spec: JointCrashSpec,
) -> tuple[float, pd.DataFrame]:
    """Score C on the last 36 matured rows using three embargoed folds."""
    features = design_matrix(indicators, model).loc[:cutoff]
    labels = event.reindex(features.index)
    complete = features.notna().all(axis=1) & labels.notna()
    validation = features.index[complete][-spec.inner_months :]
    if len(validation) != spec.inner_months:
        raise JointCrashContractError(
            f"{model} needs {spec.inner_months} matured rows for nested validation",
        )
    fold_losses = np.empty((len(spec.candidates), spec.inner_months // spec.fold_months))
    rows: list[dict[str, str | int | float]] = []
    for fold, start in enumerate(range(0, spec.inner_months, spec.fold_months)):
        validation_months = validation[start : start + spec.fold_months]
        inner_cutoff = validation_months[0] - spec.lag_months
        train_mask = complete & (features.index <= inner_cutoff)
        train_features = features.loc[train_mask]
        train_event = labels.loc[train_mask]
        if len(train_features) < spec.inner_min_train:
            raise JointCrashContractError(
                f"{model} inner fold {fold} has {len(train_features)} training rows",
            )
        validation_features = features.loc[validation_months]
        validation_event = labels.loc[validation_months].to_numpy(dtype=np.float64)
        for candidate_index, c_value in enumerate(spec.candidates):
            fitted = fit_ridge(train_features, train_event, c_value)
            loss = float(np.square(fitted.predict(validation_features) - validation_event).mean())
            fold_losses[candidate_index, fold] = loss
            rows.append({
                "model": model,
                "fold": fold,
                "C": c_value,
                "brier": loss,
                "train_n": len(train_features),
                "train_last": str(train_features.index[-1]),
                "validation_first": str(validation_months[0]),
                "validation_last": str(validation_months[-1]),
            })
    return select_one_se(spec.candidates, fold_losses), pd.DataFrame(rows)


def matured_frequency(
    event: pd.Series,
    months: pd.PeriodIndex,
    lag_months: int,
) -> pd.Series:
    """Use every event label matured by each forecast month."""
    ordered = event.sort_index()
    values = [
        float(ordered.loc[ordered.index <= month - lag_months].dropna().mean())
        for month in months
    ]
    return pd.Series(values, index=months, dtype=float)


def build_forecasts(
    indicators: pd.DataFrame,
    event: pd.Series,
    spec: JointCrashSpec = DEFAULT_SPEC,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce every monthly A forecast and annual selected-C diagnostics."""
    months = pd.period_range(spec.first_forecast, spec.last_forecast, freq="M")
    probabilities = pd.DataFrame(np.nan, index=months, columns=list(MODEL_COLUMNS))
    metadata: list[dict[str, str | int | float]] = []
    for year in range(spec.first_forecast.year, spec.last_forecast.year + 1):
        january = pd.Period(f"{year}-01", "M")
        cutoff = january - spec.lag_months
        forecast_months = months[months.year == year]
        for model in MODEL_COLUMNS:
            features = design_matrix(indicators, model)
            labels = event.reindex(features.index)
            train_mask = (
                (features.index <= cutoff)
                & features.notna().all(axis=1)
                & labels.notna()
            )
            train_features = features.loc[train_mask]
            if len(train_features) < spec.min_train:
                raise JointCrashContractError(
                    f"{model} January {year} has {len(train_features)} training rows",
                )
            chosen_c, diagnostics = nested_select_c(
                indicators,
                event,
                cutoff,
                model,
                spec,
            )
            fitted = fit_ridge(train_features, labels.loc[train_mask], chosen_c)
            query = features.reindex(forecast_months)
            valid_query = query.notna().all(axis=1)
            probabilities.loc[forecast_months[valid_query], model] = fitted.predict(
                query.loc[valid_query],
            )
            selected = diagnostics.loc[diagnostics["C"] == chosen_c, "brier"]
            metadata.append({
                "year": year,
                "model": model,
                "chosen_C": chosen_c,
                "train_n": len(train_features),
                "train_last": str(train_features.index[-1]),
                "cv_mean_brier": float(selected.mean()),
                "cv_fold_se": float(selected.std(ddof=1) / np.sqrt(len(selected))),
            })
    output = probabilities.assign(
        frequency=matured_frequency(event, months, spec.lag_months),
        event=event.reindex(months),
    )
    output.insert(0, "month", months.astype(str))
    output = output.loc[:, ["month", "event", *MODEL_COLUMNS, "frequency"]]
    return output.reset_index(drop=True), pd.DataFrame(metadata)


def build_hysteresis_schedules(
    forecasts: pd.DataFrame,
    execution_months: pd.PeriodIndex,
) -> dict[str, MonthlyWeights]:
    """Build prior-month A0, A1, and trend target schedules after the parent gate."""
    indexed = forecasts.set_index(pd.PeriodIndex(forecasts["month"], freq="M"))
    signal_months = execution_months - 1
    frequency = indexed["frequency"].reindex(signal_months)
    schedules: dict[str, MonthlyWeights] = {}
    for model in MODEL_COLUMNS:
        probability = indexed[model].reindex(signal_months)
        if probability.isna().any() or frequency.isna().any():
            raise JointCrashContractError(f"Missing {model} signal for requested schedule")
        defensive = hysteresis(probability, frequency * 1.5, frequency)
        schedules[model] = {
            str(month): {"GLD": 0.5, "BIL": 0.5} if bool(flag) else {"QQQ": 1.0}
            for month, flag in zip(execution_months, defensive, strict=True)
        }
    return schedules
