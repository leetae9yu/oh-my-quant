"""Causal six-model forecasts for the frozen daily risk benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, assert_never

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
from numpy.typing import NDArray

from omq.research.risk_scores import empirical_tail, normal_tail, t5_tail

Array = NDArray[np.float64]
Model = Literal["N252", "T252", "HS252", "EN94", "ET94", "FHS94"]
MODELS: Final[tuple[Model, ...]] = (
    "N252",
    "T252",
    "HS252",
    "EN94",
    "ET94",
    "FHS94",
)
ALPHAS: Final = (0.05, 0.01)
HORIZONS: Final = (1, 21)
WINDOW: Final = 252
LAMBDA: Final = 0.94


@dataclass(frozen=True, slots=True)
class ForecastRequest:
    """One target's ordered daily log returns and provenance."""

    returns: pd.Series
    target: str
    currency: str
    sources: pd.Series | None = None
    provenance_suffix: str = ""
    first_origin: pd.Timestamp | None = None


class RiskForecastError(ValueError):
    """Invalid ordered return input at the forecasting boundary."""

    detail: str

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _rolling_sums(values: Array, horizon: int) -> Array:
    if horizon == 1:
        return values.copy()
    return np.convolve(values, np.ones(horizon), mode="valid")


def _centered_scenarios(values: Array, horizon: int, mean: float) -> Array:
    scenarios = _rolling_sums(values, horizon)
    return scenarios - scenarios.mean() + horizon * mean


def _ewma_state(values: Array) -> tuple[Array, Array]:
    """Return causal standardized residuals and next-period EWMA variances."""
    count = len(values)
    residuals = np.full(count, np.nan)
    next_variances = np.full(count, np.nan)
    variance = float(np.var(values[:WINDOW], ddof=1))
    for position in range(WINDOW, count):
        mean_before = float(np.mean(values[position - WINDOW:position]))
        if variance <= 0 or not np.isfinite(variance):
            break
        innovation = values[position] - mean_before
        residuals[position] = innovation / np.sqrt(variance)
        variance = LAMBDA * variance + (1 - LAMBDA) * innovation * innovation
        next_variances[position] = variance
    return residuals, next_variances


def _provenance(request: ForecastRequest, position: int) -> str:
    if request.sources is None:
        source_flag = "sources=unspecified"
    else:
        observed = request.sources.iloc[position - WINDOW + 1:position + 1]
        source_flag = "sources=" + ",".join(sorted(map(str, observed.unique())))
    return ";".join(filter(None, (source_flag, request.provenance_suffix)))


def forecast_target(request: ForecastRequest) -> pd.DataFrame:
    """Issue every causal forecast after EWMA warmup and residual maturation."""
    series = request.returns.astype(float)
    values: Array = np.asarray(series.to_numpy(), dtype=np.float64)
    if (
        not isinstance(series.index, pd.DatetimeIndex)
        or not series.index.is_monotonic_increasing
        or series.index.has_duplicates
        or not np.isfinite(values).all()
    ):
        raise RiskForecastError(
            "returns require a unique ordered DatetimeIndex and finite values"
        )
    if len(values) < 2 * WINDOW:
        raise RiskForecastError("at least 504 daily returns are required")
    residuals, ewma_variances = _ewma_state(values)
    rows: list[dict[str, str | float | int | pd.Timestamp | None]] = []
    for position in range(2 * WINDOW - 1, len(values)):
        if request.first_origin is not None and series.index[position] < request.first_origin:
            continue
        history = values[position - WINDOW + 1:position + 1]
        residual_history = residuals[position - WINDOW + 1:position + 1]
        if not np.isfinite(residual_history).all():
            continue
        shared_mean = float(history.mean())
        sample_variance = float(np.var(history, ddof=1))
        ewma_variance = float(ewma_variances[position])
        provenance = _provenance(request, position)
        for horizon in HORIZONS:
            label_position = position + horizon
            label_available = label_position < len(values)
            label_end = (
                series.index[label_position] if label_available else None
            )
            y = (
                float(values[position + 1:label_position + 1].sum())
                if label_available
                else float("nan")
            )
            hs = _centered_scenarios(history, horizon, shared_mean)
            fhs = _centered_scenarios(
                residual_history, horizon, 0.0
            ) * np.sqrt(ewma_variance) + horizon * shared_mean
            distribution_variances = {
                "N252": horizon * sample_variance,
                "T252": horizon * sample_variance,
                "HS252": float(np.var(hs, ddof=0)),
                "EN94": horizon * ewma_variance,
                "ET94": horizon * ewma_variance,
                "FHS94": float(np.var(fhs, ddof=0)),
            }
            for alpha in ALPHAS:
                for model in MODELS:
                    match model:
                        case "N252":
                            tail = normal_tail(
                                horizon * shared_mean,
                                distribution_variances[model],
                                alpha,
                            )
                        case "T252":
                            tail = t5_tail(
                                horizon * shared_mean,
                                distribution_variances[model],
                                alpha,
                            )
                        case "HS252":
                            tail = empirical_tail(hs, alpha)
                        case "EN94":
                            tail = normal_tail(
                                horizon * shared_mean,
                                distribution_variances[model],
                                alpha,
                            )
                        case "ET94":
                            tail = t5_tail(
                                horizon * shared_mean,
                                distribution_variances[model],
                                alpha,
                            )
                        case "FHS94":
                            tail = empirical_tail(fhs, alpha)
                        case unreachable:
                            assert_never(unreachable)
                    rows.append({
                        "target": request.target,
                        "currency": request.currency,
                        "origin": series.index[position],
                        "issue": series.index[position],
                        "latest_input": series.index[position],
                        "label_end": label_end,
                        "horizon": horizon,
                        "alpha": alpha,
                        "model": model,
                        "mean": horizon * shared_mean,
                        "var": distribution_variances[model],
                        "q": tail.q,
                        "e": tail.e,
                        "y": y,
                        "provenance_flags": provenance,
                        "failure_status": "complete",
                    })
    return pd.DataFrame(rows)
