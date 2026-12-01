"""Assemble the historical daily factor matrix from local raw inputs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from omq.models.factors import FACTORS

SPY, QQQ = 84398, 86755


@dataclass(frozen=True, slots=True)
class FactorHistory:
    days: pd.DatetimeIndex
    daily: np.ndarray
    yields: np.ndarray


def _on(series: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    series = series.dropna()
    return series.reindex(series.index.union(days)).ffill().reindex(days).to_numpy(dtype=float)


def load_factor_history(root: Path, first: str = "1999-04-02") -> FactorHistory:
    """US sessions from `first` to 2025-12-31 with every factor observed."""
    etf = pd.read_parquet(root / "data/raw/crsp_etf_daily.parquet")
    yields = pd.read_parquet(root / "data/raw/treasury_yields.parquet")
    gold = pd.read_parquet(root / "data/raw/lbma_gold_pm.parquet")
    fx = pd.read_parquet(root / "data/raw/fx_gbp_daily.parquet")
    spy = etf.loc[etf["permno"] == SPY].set_index("date")["ret"]
    days = pd.DatetimeIndex(spy.index[spy.index >= pd.Timestamp(first)]).sort_values()
    qqq = etf.loc[etf["permno"] == QQQ].set_index("date")["ret"].reindex(days)
    rates = yields.set_index(pd.DatetimeIndex(yields["date"]))
    level = np.column_stack([_on(rates["3 Mo"] / 100, days), _on(rates["20 Yr"] / 100, days)])
    gold_usd = _on(gold.set_index(pd.DatetimeIndex(gold["date"]))["usd"], days)
    actual = fx.loc[fx["exrattpd"] == "AR"].pivot(index="date", columns="tocurd", values="exratd")
    krw = _on(actual["KRW"] / actual["USD"], days)
    spy_log = np.log1p(spy.reindex(days).to_numpy(dtype=float))
    daily = np.column_stack([
        spy_log,
        np.log1p(qqq.to_numpy(dtype=float)) - spy_log,
        np.r_[np.nan, np.diff(level[:, 0])],
        np.r_[np.nan, np.diff(level[:, 1])],
        np.r_[np.nan, np.diff(np.log(gold_usd))],
        np.r_[np.nan, np.diff(np.log(krw))],
    ])
    keep = np.isfinite(daily).all(axis=1)
    if keep[1:].sum() < len(days) - 2 or daily.shape[1] != len(FACTORS):
        raise ValueError(f"Factor history has {int((~keep[1:]).sum())} missing sessions")
    return FactorHistory(days[keep], daily[keep], level[keep])
