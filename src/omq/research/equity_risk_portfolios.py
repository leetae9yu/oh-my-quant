"""Secondary risk-sort portfolio and missing-return sensitivity diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import numpy as np
import polars as pl

from omq.research.equity_risk_contracts import (
    PORTFOLIO_COST_RATE,
    prediction_specs,
)


class MissingScenario(StrEnum):
    """Registered treatments for missing portfolio returns."""

    OBSERVED_ONLY = "observed_only"
    ZERO = "missing_zero"
    MINUS_ONE = "missing_minus_one"


@dataclass(frozen=True, slots=True)
class RiskSelection:
    """Equal-weight low- and high-predicted-risk security identifiers."""

    low: tuple[int, ...]
    high: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RiskHoldings:
    """End-of-month relative values within each unit-notional leg."""

    low: tuple[tuple[int, float], ...] | None
    high: tuple[tuple[int, float], ...] | None


@dataclass(frozen=True, slots=True)
class PortfolioState:
    """Scenario-specific drifted weights carried across annual shards."""

    holdings: tuple[tuple[str, RiskHoldings], ...] = ()


@dataclass(frozen=True, slots=True)
class PortfolioDiagnostics:
    """Monthly portfolio rows plus the final selections."""

    rows: pl.DataFrame
    state: PortfolioState


def _select_risk_tails(
    permnos: np.ndarray,
    forecast: np.ndarray,
) -> RiskSelection | None:
    valid_indices = np.flatnonzero(np.isfinite(forecast))
    if len(valid_indices) < 10:
        return None
    ordered = valid_indices[
        np.lexsort((permnos[valid_indices], forecast[valid_indices]))
    ]
    count = max(1, len(ordered) // 5)
    return RiskSelection(
        low=tuple(int(value) for value in permnos[ordered[:count]]),
        high=tuple(int(value) for value in permnos[ordered[-count:]]),
    )


def _traded_notional(
    current: RiskSelection,
    previous: RiskHoldings | None,
) -> float:
    if previous is None:
        return 2.0
    if previous.low is None or previous.high is None:
        return np.nan

    def leg_turnover(now: tuple[int, ...], before: tuple[tuple[int, float], ...]) -> float:
        current_weight = 1.0 / len(now)
        prior = dict(before)
        names = set(now) | set(prior)
        return sum(
            abs(
                (current_weight if name in now else 0.0)
                - prior.get(name, 0.0)
            )
            for name in names
        )

    return (
        leg_turnover(current.low, previous.low)
        + leg_turnover(current.high, previous.high)
    )


def _drift_leg(
    permnos: np.ndarray, returns: np.ndarray, names: tuple[int, ...],
    scenario: MissingScenario,
) -> tuple[tuple[int, float], ...] | None:
    selected = np.isin(permnos, np.asarray(names, dtype=np.int64))
    values = returns[selected]
    if scenario == MissingScenario.OBSERVED_ONLY and not np.isfinite(values).all():
        return None
    if scenario == MissingScenario.ZERO:
        values = np.nan_to_num(values, nan=0.0)
    elif scenario == MissingScenario.MINUS_ONE:
        values = np.nan_to_num(values, nan=-1.0)
    growth = 1 + values
    total = float(growth.sum())
    if total == 0:
        return ()
    return tuple(
        (int(name), float(weight))
        for name, weight in zip(permnos[selected], growth / total, strict=True)
    )


def _leg_mean(
    permnos: np.ndarray,
    returns: np.ndarray,
    names: tuple[int, ...],
    scenario: MissingScenario,
) -> float:
    values = returns[np.isin(permnos, np.asarray(names, dtype=np.int64))]
    match scenario:
        case MissingScenario.OBSERVED_ONLY:
            values = values[np.isfinite(values)]
        case MissingScenario.ZERO:
            values = np.nan_to_num(values, nan=0.0)
        case MissingScenario.MINUS_ONE:
            values = np.nan_to_num(values, nan=-1.0)
        case unreachable:
            assert_never(unreachable)
    return float(np.mean(values)) if len(values) else np.nan


def risk_sort_portfolios(
    predictions: pl.DataFrame,
    initial_state: PortfolioState | None = None,
) -> PortfolioDiagnostics:
    """Unit-notional leg spreads with within-leg drift and transaction-cost proxy.

    Each leg is normalized to one unit at a rebalance. Costs use both sides'
    unhalved traded notional. This is not a self-financing margin account:
    inter-leg financing, stock borrow, taxes and exact fee sizing are unmodeled.
    Unknown observed-only marks leave the next turnover unidentifiable.
    """
    rows: list[dict[str, str | int | float]] = []
    previous = {} if initial_state is None else dict(initial_state.holdings)
    for month_frame in predictions.partition_by("target_month", maintain_order=True):
        month = str(month_frame.get_column("target_month").item(0))
        permnos = np.asarray(
            month_frame.get_column("permno").to_numpy(), dtype=np.int64
        )
        returns = np.asarray(
            month_frame.get_column("target_return").to_numpy(), dtype=np.float64
        )
        for spec in prediction_specs():
            forecast = np.asarray(
                month_frame.get_column(spec.column).to_numpy(), dtype=np.float64
            )
            selection = _select_risk_tails(permnos, forecast)
            if selection is None:
                continue
            selected = np.isin(
                permnos,
                np.asarray((*selection.low, *selection.high), dtype=np.int64),
            )
            missing = int((~np.isfinite(returns[selected])).sum())
            for scenario in MissingScenario:
                key = f"{spec.family.value}:{spec.feature_set.value}:{scenario.value}"
                turnover = _traded_notional(selection, previous.get(key))
                previous[key] = RiskHoldings(
                    _drift_leg(permnos, returns, selection.low, scenario),
                    _drift_leg(permnos, returns, selection.high, scenario),
                )
                gross = _leg_mean(
                    permnos, returns, selection.low, scenario
                ) - _leg_mean(permnos, returns, selection.high, scenario)
                rows.append({
                    "target_month": month,
                    "model_family": spec.family.value,
                    "feature_set": spec.feature_set.value,
                    "missing_scenario": scenario.value,
                    "low_names": len(selection.low),
                    "high_names": len(selection.high),
                    "missing_selected_returns": missing,
                    "gross_usd_return": gross,
                    "traded_notional": turnover,
                    "cost_rate": PORTFOLIO_COST_RATE,
                    "spread_after_transaction_cost_proxy": (
                        gross - PORTFOLIO_COST_RATE * turnover
                    ),
                })
    return PortfolioDiagnostics(
        rows=pl.DataFrame(rows),
        state=PortfolioState(tuple(sorted(previous.items()))),
    )
