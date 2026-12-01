"""Frozen policy identities and causal discretionary calendars."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioMarket
from omq.strategies.hedge_routing import fundings

TIMING_MODELS: Final = frozenset(("P02", "P06", "P07", "P08", "P09", "P13", "P14", "P17", "P18", "P21", "P22", "P23"))
MARKET_MODELS: Final = tuple(f"P{number:02d}" for number in range(1, 21) if number not in (17, 18))


class Cadence(StrEnum):
    DAILY = "D"
    WEEKLY = "W"
    MONTHLY = "M"


@dataclass(frozen=True, slots=True)
class PolicySpec:
    mechanism: str
    cadence: Cadence
    control: bool = False

    @property
    def name(self) -> str:
        prefix = "C_" if self.control else ""
        return f"{prefix}{self.mechanism}_{self.cadence.value}"


def registered_policies() -> tuple[PolicySpec, ...]:
    records: list[PolicySpec] = []
    for number in range(1, 25):
        model = f"P{number:02d}"
        cadences = (Cadence.WEEKLY, Cadence.DAILY, Cadence.MONTHLY) if model in TIMING_MODELS else (Cadence.WEEKLY,)
        records.extend(PolicySpec(model, cadence) for cadence in cadences)
    return tuple(records)


def decision_dates(
    market: PortfolioMarket, cadence: Cadence, first_month: str, last_month: str,
) -> tuple[pd.Timestamp, ...]:
    """Include first funding and keep the earliest signal for each next close."""
    deposits = pd.DatetimeIndex(fundings(first_month, last_month))
    first = deposits[0]
    last_us_month = pd.Period(last_month, freq="M")
    us_months = market.closes.tz_convert("America/New_York").tz_localize(None).to_period("M")
    liquidation = int(np.flatnonzero(us_months == last_us_month)[-1])
    end = market.closes[liquidation]
    match cadence:
        case Cadence.DAILY:
            candidates = market.closes.normalize() + pd.Timedelta(hours=9)
        case Cadence.WEEKLY:
            candidates = pd.date_range(first.normalize(), end.normalize(), freq="W-MON") + pd.Timedelta(hours=9)
        case Cadence.MONTHLY:
            candidates = deposits
        case unreachable:
            assert_never(unreachable)
    candidates = pd.DatetimeIndex([first, *candidates]).sort_values().unique()
    candidates = candidates[(candidates >= first) & (candidates < end)]
    positions = market.closes.searchsorted(candidates, side="right")
    valid = (positions > 0) & (positions <= liquidation)
    candidates, positions = candidates[valid], positions[valid]
    _, earliest = np.unique(positions, return_index=True)
    return tuple(pd.Timestamp(at) for at in candidates[np.sort(earliest)])


def primary_identifiers() -> tuple[str, ...]:
    mechanisms = tuple(spec.name for spec in registered_policies())
    timing = tuple(
        f"{model}_{left}-W"
        for model in sorted(TIMING_MODELS) for left in ("D", "M")
    )
    return (*mechanisms, *timing)
