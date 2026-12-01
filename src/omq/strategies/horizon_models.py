"""Quarterly allocations from past-only 12-month KRW return forecasts."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from omq.strategies.cpu_models import ModelRun, predict_one
from omq.strategies.mean_reversion import RISK_TICKERS
from omq.strategies.ridge_baseline import MIN_TRAIN_MONTHS
from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import MonthlySamples, RidgePanel, monthly_samples

ROTATION_HURDLE = 0.10


def monthly_horizon_weights(
    data: RidgePanel, first_month: str, last_month: str
) -> ModelRun:
    """Pick one risk asset quarterly after 60 complete 12-month labels."""
    samples = monthly_samples(data, first_month, last_month, horizon_months=12)
    fallback = monthly_regime_weights(
        data.usd_returns["SPY"], first_month, last_month
    )
    schedule: dict[str, dict[str, float]] = {}
    predictions: dict[str, tuple[float, ...]] = {}
    means: dict[str, tuple[float, ...]] = {}
    targets: dict[str, tuple[float, ...]] = {}
    first_model_index: int | None = None
    for i, month in enumerate(samples.months):
        key = f"{month:%Y-%m}"
        if samples.label_ends[i] is not None:
            targets[key] = tuple(float(value) for value in samples.targets[i])
        eligible = samples.available(i)
        if len(eligible) < MIN_TRAIN_MONTHS:
            schedule[key] = fallback[key]
            continue
        if first_model_index is None:
            first_model_index = i
        if (i - first_model_index) % 3 != 0:
            schedule[key] = schedule[f"{samples.months[i - 1]:%Y-%m}"]
            continue
        x, y = samples.features[eligible], samples.targets[eligible]
        forecast = predict_one(x, y, samples.features[i:i + 1], "extra_trees")
        schedule[key] = {RISK_TICKERS[int(np.argmax(forecast))]: 1.0}
        predictions[key] = tuple(float(value) for value in forecast)
        means[key] = tuple(float(value) for value in y.mean(axis=0))
    return ModelRun(
        schedule, predictions, means, targets, next(iter(predictions))
    )


def qqq_hurdle_schedule(result: ModelRun) -> dict[str, dict[str, float]]:
    """Own QQQ unless a 12-month forecast favors another ETF by 10pp."""
    schedule: dict[str, dict[str, float]] = {}
    target: dict[str, float] = {"QQQ": 1.0}
    for month, fallback in result.schedule.items():
        if month < result.first_model_month:
            schedule[month] = fallback
            continue
        if month in result.predictions:
            forecast = result.predictions[month]
            leader = int(np.argmax(forecast))
            target = (
                {RISK_TICKERS[leader]: 1.0}
                if leader != 1 and forecast[leader] - forecast[1] > ROTATION_HURDLE
                else {"QQQ": 1.0}
            )
        schedule[month] = target
    return schedule


def qqq_relative_gate_schedule(
    result: ModelRun, usd_returns: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Require QQQ to lag SPY over 63 completed closes before rotating away."""
    proposed = qqq_hurdle_schedule(result)
    closes = pd.DatetimeIndex(usd_returns.index)
    returns = usd_returns[["SPY", "QQQ"]].to_numpy(dtype=float)
    schedule: dict[str, dict[str, float]] = {}
    target: dict[str, float] = {"QQQ": 1.0}
    for month, fallback in proposed.items():
        if month < result.first_model_month:
            schedule[month] = fallback
            continue
        if month in result.predictions:
            funding = (
                (pd.Timestamp(month + "-01") + pd.offsets.BDay(0))
                .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
            )
            buy = int(closes.searchsorted(funding, side="right"))
            prior = np.prod(1 + returns[buy - 63:buy], axis=0) - 1
            target = (
                proposed[month] if prior[1] < prior[0] else {"QQQ": 1.0}
            )
        schedule[month] = target
    return schedule


def rate_shock_guard(
    result: ModelRun,
    data: RidgePanel,
    schedule: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Hold BIL when the prior 13-week 20Y yield rose at least 0.5pp."""
    closes = pd.DatetimeIndex(data.usd_returns.index)
    us_days = closes.tz_convert("America/New_York").tz_localize(None).normalize()
    yields = data.rates.set_index("date")["20 Yr"]
    rates = (
        yields.reindex(yields.index.union(us_days))
        .ffill().reindex(us_days).to_numpy(dtype=float)
    )
    guarded: dict[str, dict[str, float]] = {}
    for month, target in schedule.items():
        if month < result.first_model_month:
            guarded[month] = dict(target)
            continue
        funding = (
            (pd.Timestamp(month + "-01") + pd.offsets.BDay(0))
            .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        )
        buy = int(closes.searchsorted(funding, side="right"))
        shock = rates[buy - 2] - rates[buy - 65] >= 0.5
        guarded[month] = {"BIL": 1.0} if shock else dict(target)
    return guarded


def qqq_skill_gate_schedule(
    result: ModelRun, samples: MonthlySamples,
) -> dict[str, dict[str, float]]:
    """Allow a rotation only after 12 matured forecasts beat a past-only mean."""
    proposed = qqq_hurdle_schedule(result)
    positions = {f"{month:%Y-%m}": i for i, month in enumerate(samples.months)}
    guarded: dict[str, dict[str, float]] = {}
    target = {"QQQ": 1.0}
    for month, fallback in proposed.items():
        if month < result.first_model_month:
            guarded[month] = fallback
            continue
        if month in result.predictions:
            current = positions[month]
            completed: list[str] = []
            for prior in result.predictions:
                index = positions[prior]
                end = samples.label_ends[index]
                if index < current and end is not None and end < samples.fundings[current]:
                    completed.append(prior)
            completed = completed[-12:]
            if len(completed) == 12:
                actual = [
                    float(samples.targets[positions[prior], 3]
                          - samples.targets[positions[prior], 1])
                    for prior in completed
                ]
                predicted = [
                    result.predictions[prior][3] - result.predictions[prior][1]
                    for prior in completed
                ]
                baseline = [
                    result.means[prior][3] - result.means[prior][1]
                    for prior in completed
                ]
                model_loss = sum((p - a) ** 2 for p, a in zip(predicted, actual, strict=True))
                mean_loss = sum((b - a) ** 2 for b, a in zip(baseline, actual, strict=True))
                if model_loss < mean_loss:
                    target = proposed[month]
                else:
                    target = {"QQQ": 1.0}
            else:
                target = {"QQQ": 1.0}
        guarded[month] = target
    return guarded
