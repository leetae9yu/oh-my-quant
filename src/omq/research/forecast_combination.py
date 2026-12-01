"""Causal equal-mean forecast combination and preregistered C1 diagnostics."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Final, override

import numpy as np
import numpy.typing as npt
import pandas as pd

from omq.research.indicator_screen import causal_forecasts, hysteresis
from omq.research.paired_bootstrap import BootstrapSpec, circular_block_mean_ci

FORECAST_SPEC_VERSION: Final = "C1_equal_mean_v1"
CACHE_INPUT_HASH: Final = "_input_hash"
CACHE_SPEC_HASH: Final = "_spec_hash"

type WeightMap = dict[str, float]
type MonthlyWeights = dict[str, WeightMap]
type NamedSchedule = dict[str, MonthlyWeights]


@dataclass(frozen=True, slots=True)
class CombinationSpec:
    """Fixed settings for the ten-model C1 forecast combination."""

    indicators: tuple[str, ...]
    first_forecast: pd.Period
    lag_months: int = 4
    min_train: int = 120
    on_multiple: float = 1.5


@dataclass(frozen=True, slots=True)
class EvaluationPeriod:
    """Inclusive monthly evaluation bounds."""

    label: str
    first: pd.Period
    last: pd.Period


@dataclass(frozen=True, slots=True)
class ForecastContractError(ValueError):
    """Raised when inputs cannot satisfy the preregistered C1 contract."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def probability_column(indicator: str) -> str:
    """Return the cache column for one indicator's logistic probability."""
    return f"p_{indicator}"


def forecast_spec_hash(spec: CombinationSpec) -> str:
    """Hash every setting that changes fitted probabilities or routing."""
    payload = {
        "version": FORECAST_SPEC_VERSION,
        "indicators": spec.indicators,
        "first_forecast": str(spec.first_forecast),
        "lag_months": spec.lag_months,
        "min_train": spec.min_train,
        "on_multiple": spec.on_multiple,
        "code_hash": sha256(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("indicator_screen.py").read_bytes()
        ).hexdigest(),
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def forecast_input_hash(
    indicators: pd.DataFrame,
    event: pd.Series,
    spec: CombinationSpec,
) -> str:
    """Hash the exact ordered monthly features and event labels used by C1."""
    selected = indicators.loc[:, list(spec.indicators)]
    digest = sha256()
    for frame in (selected, event.rename("event").to_frame()):
        digest.update("|".join(map(str, frame.columns)).encode())
        digest.update("|".join(map(str, frame.dtypes)).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def matured_event_frequency(
    event: pd.Series,
    months: pd.PeriodIndex,
    lag_months: int,
) -> pd.Series:
    """Use all event rows matured by each forecast month, regardless of feature data."""
    ordered = event.sort_index()
    values: list[float] = []
    for month in months:
        matured = ordered.loc[ordered.index <= month - lag_months].dropna()
        values.append(float(matured.mean()) if len(matured) else np.nan)
    return pd.Series(values, index=months, name="frequency", dtype=float)


def build_forecast_table(
    indicators: pd.DataFrame,
    event: pd.Series,
    spec: CombinationSpec,
) -> pd.DataFrame:
    """Fit the individual causal logistics and combine only complete model rows."""
    missing = set(spec.indicators).difference(indicators.columns)
    if missing:
        raise ForecastContractError(f"Missing C1 indicators: {sorted(missing)}")
    if len(spec.indicators) != len(set(spec.indicators)):
        raise ForecastContractError("C1 indicator names must be unique")

    months = pd.PeriodIndex(
        indicators.index[indicators.index >= spec.first_forecast],
        freq="M",
    )
    table = pd.DataFrame(index=months)
    for indicator in spec.indicators:
        fitted = causal_forecasts(
            indicators[indicator],
            event,
            spec.first_forecast,
            spec.lag_months,
            spec.min_train,
        )
        table[probability_column(indicator)] = fitted["model"].reindex(months)

    model_columns = [probability_column(name) for name in spec.indicators]
    table["combination_probability"] = table[model_columns].mean(axis=1, skipna=False)
    table["frequency"] = matured_event_frequency(event, months, spec.lag_months)
    table["event"] = event.reindex(months)
    table.index.name = "month"
    return table


def load_or_build_forecasts(
    cache_path: Path,
    indicators: pd.DataFrame,
    event: pd.Series,
    spec: CombinationSpec,
) -> tuple[pd.DataFrame, bool]:
    """Return hash-valid cached forecasts or fit and cache a replacement."""
    input_hash = forecast_input_hash(indicators, event, spec)
    spec_hash = forecast_spec_hash(spec)
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        valid_metadata = (
            len(cached) > 0
            and CACHE_INPUT_HASH in cached
            and CACHE_SPEC_HASH in cached
            and cached[CACHE_INPUT_HASH].eq(input_hash).all()
            and cached[CACHE_SPEC_HASH].eq(spec_hash).all()
        )
        if valid_metadata:
            months = pd.PeriodIndex(cached.pop("month"), freq="M")
            cached = cached.drop(columns=[CACHE_INPUT_HASH, CACHE_SPEC_HASH])
            cached.index = months
            cached.index.name = "month"
            return cached, True

    forecasts = build_forecast_table(indicators, event, spec)
    stored = forecasts.reset_index()
    stored["month"] = stored["month"].astype(str)
    stored[CACHE_INPUT_HASH] = input_hash
    stored[CACHE_SPEC_HASH] = spec_hash
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    stored.to_parquet(cache_path, index=False)
    return forecasts, False


def common_scoring_frame(
    forecasts: pd.DataFrame,
    spec: CombinationSpec,
) -> pd.DataFrame:
    """Keep only rows with all ten models, trend baseline, frequency, and event."""
    model_columns = [probability_column(name) for name in spec.indicators]
    required = model_columns + ["combination_probability", "frequency", "event"]
    missing = set(required).difference(forecasts.columns)
    if missing:
        raise ForecastContractError(f"Missing forecast columns: {sorted(missing)}")
    return forecasts.loc[:, required].dropna()


def passes_all_six(metrics: pd.DataFrame) -> bool:
    """Require strict wins against both baselines in exactly three periods."""
    required = {"beats_frequency", "beats_trend_200"}
    return (
        len(metrics) == 3
        and required.issubset(metrics.columns)
        and bool(metrics["beats_frequency"].all())
        and bool(metrics["beats_trend_200"].all())
    )


def evaluate_combination(
    forecasts: pd.DataFrame,
    spec: CombinationSpec,
    periods: tuple[EvaluationPeriod, ...],
    bootstrap: BootstrapSpec,
) -> pd.DataFrame:
    """Score common months and add paired bootstrap diagnostics without selecting on them."""
    common = common_scoring_frame(forecasts, spec)
    trend_column = probability_column("trend_200")
    rows: list[dict[str, str | int | float | bool]] = []
    for period in periods:
        frame = common.loc[(common.index >= period.first) & (common.index <= period.last)]
        if frame.empty:
            raise ForecastContractError(f"No common valid months in {period.label}")
        actual: npt.NDArray[np.float64] = frame["event"].to_numpy(dtype=np.float64)
        combination_probability: npt.NDArray[np.float64] = frame[
            "combination_probability"
        ].to_numpy(dtype=np.float64)
        frequency: npt.NDArray[np.float64] = frame["frequency"].to_numpy(dtype=np.float64)
        trend: npt.NDArray[np.float64] = frame[trend_column].to_numpy(dtype=np.float64)
        combination_loss = np.square(combination_probability - actual)
        frequency_loss = np.square(frequency - actual)
        trend_loss = np.square(trend - actual)
        frequency_difference = combination_loss - frequency_loss
        trend_difference = combination_loss - trend_loss
        frequency_ci = circular_block_mean_ci(frequency_difference, bootstrap)
        trend_ci = circular_block_mean_ci(trend_difference, bootstrap)
        rows.append({
            "period": period.label,
            "first": str(period.first),
            "last": str(period.last),
            "observed_first": str(frame.index[0]),
            "observed_last": str(frame.index[-1]),
            "missing_months": len(pd.period_range(period.first, period.last, freq="M")) - len(frame),
            "n": len(frame),
            "events": int(actual.sum()),
            "combination_brier": float(combination_loss.mean()),
            "frequency_brier": float(frequency_loss.mean()),
            "trend_200_brier": float(trend_loss.mean()),
            "difference_vs_frequency": float(frequency_difference.mean()),
            "difference_vs_frequency_ci_low": frequency_ci[0],
            "difference_vs_frequency_ci_high": frequency_ci[1],
            "difference_vs_trend_200": float(trend_difference.mean()),
            "difference_vs_trend_200_ci_low": trend_ci[0],
            "difference_vs_trend_200_ci_high": trend_ci[1],
            "beats_frequency": bool(frequency_difference.mean() < 0),
            "beats_trend_200": bool(trend_difference.mean() < 0),
        })
    metrics = pd.DataFrame(rows)
    metrics["period_pass"] = metrics["beats_frequency"] & metrics["beats_trend_200"]
    metrics["decision"] = "PASS" if passes_all_six(metrics) else "NO_PASS"
    return metrics


def build_combination_schedule(
    forecasts: pd.DataFrame,
    spec: CombinationSpec,
    execution_months: pd.PeriodIndex,
) -> NamedSchedule:
    """Apply fixed hysteresis to prior-month signals for the requested execution months."""
    signal_months = execution_months - 1
    probability = forecasts["combination_probability"].reindex(signal_months).ffill()
    frequency = forecasts["frequency"].reindex(signal_months).ffill()
    if probability.isna().any() or frequency.isna().any():
        raise ForecastContractError("Schedule starts before complete C1 signals exist")
    flags = hysteresis(probability, frequency * spec.on_multiple, frequency)
    weights: MonthlyWeights = {}
    defensive_flags: npt.NDArray[np.bool_] = flags.to_numpy(dtype=np.bool_)
    for month, defensive in zip(execution_months, defensive_flags, strict=True):
        weights[str(month)] = {"GLD": 0.5, "BIL": 0.5} if bool(defensive) else {"QQQ": 1.0}
    return {"C1_equal_mean": weights}


def write_schedule_if_passed(
    metrics: pd.DataFrame,
    schedule: NamedSchedule,
    path: Path,
) -> bool:
    """Write the schedule only after all six strict comparisons pass."""
    if not passes_all_six(metrics):
        path.unlink(missing_ok=True)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(schedule, indent=2, sort_keys=True) + "\n")
    return True
