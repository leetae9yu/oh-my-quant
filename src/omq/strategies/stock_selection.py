"""Causal, monthly CRSP large-common-stock return gate (not a trading engine)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from math import exp, log

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass(frozen=True, slots=True)
class StockMonth:
    """One security selected at the preceding completed month-end close."""

    month: date
    known_close: date
    permno: int
    cap: float
    momentum: float | None
    volatility: float | None
    forward_return: float | None
    return_flag: str | None
    delist_flag: str | None
    sic: str | None


@dataclass(frozen=True, slots=True)
class MonthScore:
    month: date
    benchmark: float
    momentum: float
    model: float | None
    momentum_hits: int
    model_hits: int | None
    momentum_sics: tuple[str, ...]
    model_sics: tuple[str, ...] | None
    bounded_cohort: int = 0
    bounded_momentum: int = 0
    bounded_model: int | None = None


def _features(row: StockMonth) -> tuple[float, float, float]:
    if row.momentum is None or row.volatility is None:
        raise ValueError(f"Missing historical features for selected security {row.permno}")
    return row.momentum, row.volatility, log(row.cap)


def _missing_outcome(row: StockMonth) -> bool:
    return row.forward_return is None or row.delist_flag in ("G", "M")


def _outcome(row: StockMonth, *, floor_missing: bool = False) -> float:
    if _missing_outcome(row):
        if floor_missing:
            return -1.0
        raise ValueError(f"Missing economic outcome for selected security {row.permno}")
    assert row.forward_return is not None
    return row.forward_return


def top500(previous_close: date, rows: Sequence[StockMonth]) -> tuple[StockMonth, ...]:
    """Rank solely by positive cap known at the preceding month-end."""
    eligible = [
        row for row in rows
        if previous_close - timedelta(days=7) <= row.known_close <= previous_close
        and (row.known_close.year, row.known_close.month) ==
            (previous_close.year, previous_close.month)
        and (row.month.year, row.month.month) ==
            ((previous_close.year + (previous_close.month == 12)), previous_close.month % 12 + 1)
        and row.cap > 0
    ]
    return tuple(sorted(eligible, key=lambda r: (-r.cap, r.permno))[:500])


def mature_training(
    rows: Sequence[StockMonth], fit_date: date, *, floor_missing: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """At January refit, pessimistically bound unavailable prior labels if requested."""
    first = date(fit_date.year - 5, 1, 1)
    eligible = [
        row for row in rows
        if first <= row.month < fit_date
        and row.momentum is not None and row.volatility is not None
        and (floor_missing or not _missing_outcome(row))
    ]
    months = {row.month.year * 12 + row.month.month for row in eligible}
    if len(months) < 60:
        raise ValueError(f"Need five complete prior label years by {fit_date}")
    x = np.array(
        [_features(row) for row in eligible],
        dtype=np.float64,
    )
    y = np.array(
        [_outcome(row, floor_missing=floor_missing) for row in eligible],
        dtype=np.float64,
    )
    return x, y


def score_month(
    previous_close: date,
    rows: Sequence[StockMonth],
    model: HistGradientBoostingRegressor | None,
    *,
    floor_missing: bool = False,
) -> MonthScore:
    """Never drop a selected future loser; floor unknown outcomes at -100% if requested."""
    cohort = top500(previous_close, rows)
    if len(cohort) != 500:
        raise ValueError(f"{previous_close}: expected 500 eligible ordinary shares, got {len(cohort)}")
    missing = sum(_missing_outcome(row) for row in cohort)
    if missing and not floor_missing:
        raise ValueError(
            f"{previous_close}: {missing} of 500 forward outcomes missing "
            "or delisting payout excluded"
        )
    candidates = [
        row for row in cohort
        if row.momentum is not None and row.volatility is not None
    ]
    if len(candidates) < 10:
        raise ValueError(f"{previous_close}: fewer than ten stocks with mature features")
    leaders = sorted(candidates, key=lambda r: (-_features(r)[0], r.permno))[:10]
    model_leaders: list[StockMonth] | None = None
    if model is not None:
        features = np.array(
            [_features(row) for row in candidates],
            dtype=np.float64,
        )
        predictions = model.predict(features)
        model_leaders = [
            candidates[i] for i in sorted(
                range(len(candidates)), key=lambda i: (-predictions[i], candidates[i].permno)
            )[:10]
        ]
    benchmark = sum(_outcome(row, floor_missing=floor_missing) for row in cohort) / 500
    chosen = sum(_outcome(row, floor_missing=floor_missing) for row in leaders) / 10
    modeled = (
        sum(_outcome(row, floor_missing=floor_missing) for row in model_leaders) / 10
        if model_leaders is not None else None
    )
    return MonthScore(
        cohort[0].month, benchmark, chosen, modeled,
        sum(_outcome(row, floor_missing=floor_missing) > benchmark for row in leaders),
        sum(_outcome(row, floor_missing=floor_missing) > benchmark for row in model_leaders)
        if model_leaders is not None else None,
        tuple((row.sic or "unknown")[:2] for row in leaders),
        tuple((row.sic or "unknown")[:2] for row in model_leaders)
        if model_leaders is not None else None,
        missing,
        sum(_missing_outcome(row) for row in leaders),
        sum(_missing_outcome(row) for row in model_leaders)
        if model_leaders is not None else None,
    )


def annualized(returns: Sequence[float]) -> float:
    if not returns:
        raise ValueError("No monthly observations")
    if any(value <= -1 for value in returns):
        return -1.0
    return exp(sum(log(1 + value) for value in returns) * 12 / len(returns)) - 1


def sic_concentration(groups: Sequence[tuple[str, ...]]) -> tuple[str, float]:
    counts = Counter(code for group in groups for code in group)
    code, n = counts.most_common(1)[0]
    return code, n / (10 * len(groups))
