"""Local inputs and FX alignment for the frozen adaptive market adapter."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import polars as pl

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_types import Array
from omq.research.conditional_inputs import LearningDaily, execution_markets, learning_daily

ROOT: Final = Path(__file__).resolve().parents[3]
OUTPUT: Final = ROOT / "data/processed/adaptive_models"


@dataclass(slots=True)
class MarketDataError(ValueError):
    detail: str

    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class AdaptiveMarketInputs:
    """Unmodified source tables; pandas indices belong to the parent contract."""

    daily: pl.DataFrame
    actions: pl.DataFrame
    symbols: Mapping[str, int]
    learning: LearningDaily
    estimated: PortfolioMarket
    fx: pl.DataFrame


def read_inputs() -> AdaptiveMarketInputs:
    raw = ROOT / "data/raw/adaptive_market"
    return AdaptiveMarketInputs(
        pl.read_parquet(raw / "daily.parquet"),
        pl.read_parquet(raw / "actions.parquet"),
        json.loads((raw / "symbols.json").read_text()),
        learning_daily(), execution_markets()["estimated_2000"],
        pl.read_parquet(ROOT / "data/raw/fx_gbp_daily_h2.parquet"),
    )


def utc_ns(index: pd.DatetimeIndex) -> np.ndarray:
    return index.tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]").view("i8")


def align_fx(raw: pl.DataFrame, closes: pd.DatetimeIndex) -> tuple[Array, Array, Array, Array]:
    """Native quotes at source-day close; learning strictly prior US day, <=7 days."""
    quotes = raw.filter(
        (pl.col("exrattpd") == "AR") & pl.col("tocurd").is_in(["USD", "KRW"])
    )
    if quotes.select("date", "tocurd").is_duplicated().any():
        raise MarketDataError("Duplicate actual FX currency/date")
    table = quotes.pivot(on="tocurd", index="date", values="exratd").sort("date")
    table = table.with_columns((pl.col("KRW") / pl.col("USD")).alias("fx")).filter(
        pl.col("fx").is_finite() & (pl.col("fx") > 0)
    )
    days = np.array(table["date"], dtype="datetime64[D]")
    values = table["fx"].to_numpy()
    index = utc_ns(kst_closes(pd.DatetimeIndex(days)))
    positions = np.searchsorted(index, utc_ns(closes), side="right") - 1
    native = np.full(len(closes), np.nan)
    native[positions >= 0] = values[positions[positions >= 0]]
    us_days = closes.tz_convert("America/New_York").tz_localize(None).to_numpy("datetime64[D]")
    prior = np.searchsorted(days, us_days, side="left") - 1
    good = prior >= 0
    good[good] &= (us_days[good] - days[prior[good]]) <= np.timedelta64(7, "D")
    learning = np.full(len(closes), np.nan)
    learning[good] = values[prior[good]]
    return index, values, native, learning
