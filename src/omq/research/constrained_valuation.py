"""Expanding forecasts for preregistered conditional-policy hypothesis C."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.research.valuation_predictability import forward_log_sum

PREDICTORS: Final = ("P1_log_cape", "P2_top500_ep")
EXPECTED_SIGNS: Final = {"P1_log_cape": -1, "P2_top500_ep": 1}
HORIZON_MONTHS: Final = 12
MIN_TRAIN_MONTHS: Final = 120


@dataclass(frozen=True, slots=True)
class ValuationForecastResult:
    """Forecast table and local fit diagnostics."""

    forecasts: pd.DataFrame
    diagnostics: pd.DataFrame


def _period_index(index: pd.Index) -> pd.PeriodIndex:
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("M")
    return pd.DatetimeIndex(index).to_period("M")


def _ols(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[float, float]:
    design = np.column_stack((np.ones(len(x)), x))
    coefficients: NDArray[np.float64] = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(coefficients[0]), float(coefficients[1])


def expanding_valuation_forecasts(
    predictor_values: pd.DataFrame,
    monthly_returns: pd.DataFrame,
) -> ValuationForecastResult:
    """Fit C0/C1 monthly using only common, fully matured 12-month labels."""
    predictors = predictor_values.loc[:, list(PREDICTORS)].copy()
    predictors.index = _period_index(predictors.index)
    returns = monthly_returns.loc[:, ["SPY", "BIL"]].copy()
    returns.index = _period_index(returns.index)
    if predictors.index.has_duplicates or returns.index.has_duplicates:
        raise ValueError("Monthly inputs require unique months")

    monthly_excess = returns["SPY"].transform(np.log1p) - returns["BIL"].transform(np.log1p)
    target = forward_log_sum(monthly_excess, HORIZON_MONTHS)
    frame = predictors.join(target.rename("target"), how="left").sort_index()
    months = _period_index(frame.index)
    x_values = frame.loc[:, list(PREDICTORS)].to_numpy(dtype=float)
    targets = frame["target"].to_numpy(dtype=float)
    forecast_rows: list[dict[str, float | int | str]] = []
    diagnostic_rows: list[dict[str, float | int | str]] = []

    for position, month in enumerate(months):
        mature_stop = max(position - HORIZON_MONTHS + 1, 0)
        common = (
            np.isfinite(x_values[:mature_stop]).all(axis=1)
            & np.isfinite(targets[:mature_stop])
        )
        x_train = x_values[:mature_stop][common]
        y_train = targets[:mature_stop][common]
        forecast: dict[str, float | int | str] = {
            "month": str(month),
            "target": float(targets[position]),
            "C0_unrestricted": np.nan,
            "C1_constrained": np.nan,
            "historical_mean": np.nan,
        }
        diagnostic: dict[str, float | int | str] = {
            "month": str(month),
            "training_count": len(y_train),
        }
        if len(y_train) >= MIN_TRAIN_MONTHS and np.isfinite(x_values[position]).all():
            unrestricted_predictions: list[float] = []
            constrained_predictions: list[float] = []
            for column, predictor in enumerate(PREDICTORS):
                intercept, beta = _ols(x_train[:, column], y_train)
                constrained_beta = beta
                constrained_intercept = intercept
                if beta * EXPECTED_SIGNS[predictor] < 0:
                    constrained_beta = 0.0
                    constrained_intercept = float(y_train.mean())
                value = float(x_values[position, column])
                unrestricted_predictions.append(intercept + beta * value)
                constrained_predictions.append(
                    max(constrained_intercept + constrained_beta * value, 0.0)
                )
                diagnostic.update({
                    f"{predictor}_intercept": intercept,
                    f"{predictor}_beta": beta,
                    f"{predictor}_constrained_intercept": constrained_intercept,
                    f"{predictor}_constrained_beta": constrained_beta,
                })
            forecast["C0_unrestricted"] = float(np.mean(unrestricted_predictions))
            forecast["C1_constrained"] = float(np.mean(constrained_predictions))
            forecast["historical_mean"] = float(y_train.mean())
        forecast_rows.append(forecast)
        diagnostic_rows.append(diagnostic)

    return ValuationForecastResult(
        pd.DataFrame(forecast_rows),
        pd.DataFrame(diagnostic_rows),
    )


def valuation_schedule(
    forecasts: pd.Series,
    spy_daily_returns: pd.Series,
    decisions: pd.Series,
) -> dict[str, dict[str, float]]:
    """Apply the identical passed-stage policy to either model's forecast series."""
    forecast_months = pd.PeriodIndex(forecasts.index, freq="M")
    forecast_ordinals = np.asarray(
        forecast_months.astype("int64"),
        dtype=np.int64,
    )
    forecast_values = forecasts.to_numpy(dtype=float)
    daily = spy_daily_returns.sort_index().dropna()
    daily_index = pd.DatetimeIndex(daily.index).to_numpy(
        dtype="datetime64[ns]"
    ).astype(np.int64)
    daily_values = daily.to_numpy(dtype=float)
    decision_months = pd.PeriodIndex(decisions.index.astype(str), freq="M")
    decision_ordinals = np.asarray(
        decision_months.astype("int64"),
        dtype=np.int64,
    )
    decision_values = pd.DatetimeIndex(decisions.to_numpy()).to_numpy(
        dtype="datetime64[ns]"
    ).astype(np.int64)
    schedule: dict[str, dict[str, float]] = {}

    for position, month in enumerate(decision_months.astype(str)):
        eligible = np.flatnonzero(
            (forecast_ordinals < decision_ordinals[position])
            & np.isfinite(forecast_values)
        )
        spy_weight = 0.0
        if len(eligible):
            latest = eligible[-1]
            forecast = float(forecast_values[latest])
            past = daily_values[daily_index < decision_values[position]][-63:]
            gap = decision_ordinals[position] - forecast_ordinals[latest]
            if gap <= 3 and len(past) == 63:
                variance = float(np.var(past, ddof=1))
                if variance == 0:
                    spy_weight = float(forecast > 0)
                else:
                    spy_weight = float(np.clip(
                        (forecast / HORIZON_MONTHS) / (3 * variance * 21),
                        0.0,
                        1.0,
                    ))
        schedule[str(month)] = {"SPY": spy_weight, "BIL": 1.0 - spy_weight}
    return schedule
