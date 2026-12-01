"""Point-in-time USD/KRW holding labels for the preregistered H2 experiment."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Final, override

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
from numpy.typing import NDArray

from omq.research.conditional_inputs import HoldingPanel
from omq.research.conditional_moments import (
    HistoryWindow,
    Moments,
    conditional_moments,
    unconditional_moments,
)

Array = NDArray[np.float64]
UNIFORM_STATES: Final = 4
MAX_FX_STALENESS_DAYS: Final = 7


@dataclass(frozen=True, slots=True)
class CurrencyRiskInputError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class FxAlignment:
    levels: pd.Series[float]
    source_dates: pd.Series[pd.Timestamp]
    staleness_days: pd.Series[float]


@dataclass(frozen=True, slots=True)
class CurrencyPanels:
    usd: HoldingPanel
    krw: HoldingPanel
    start_fx: FxAlignment
    end_fx: FxAlignment


@dataclass(frozen=True, slots=True)
class CommonCurrencyHistory:
    usd: HistoryWindow
    krw: HistoryWindow
    start_fx: FxAlignment
    end_fx: FxAlignment
    label_end: pd.DatetimeIndex
    funding: pd.Timestamp
    label_months: tuple[str, ...]
    first_fx_source_date: str
    last_fx_source_date: str
    max_fx_staleness_days: float


@dataclass(frozen=True, slots=True)
class CurrencyRiskEstimate:
    mean_usd: Array
    covariance_usd: Array
    covariance_krw: Array
    risk_cap_usd: float
    risk_cap_krw: float


def compustat_usdkrw(raw_fx: pd.DataFrame) -> pd.Series:
    """Convert GBP-based Compustat AR quotes into KRW per USD."""
    required = {"date", "tocurd", "exrattpd", "exratd"}
    if not required.issubset(raw_fx.columns):
        raise CurrencyRiskInputError("FX input lacks Compustat quote columns")
    actual = raw_fx.loc[raw_fx["exrattpd"] == "AR", list(required)]
    if actual.duplicated(["date", "tocurd"]).any():
        raise CurrencyRiskInputError("FX input has duplicate AR currency dates")
    quotes = actual.pivot(index="date", columns="tocurd", values="exratd")
    if not {"KRW", "USD"}.issubset(quotes.columns):
        raise CurrencyRiskInputError("FX input lacks paired KRW and USD AR quotes")
    paired = quotes[["KRW", "USD"]].dropna().sort_index()
    if paired.empty or not np.isfinite(paired.to_numpy(dtype=float)).all():
        raise CurrencyRiskInputError("FX input has no finite paired AR quotes")
    if (paired <= 0).any().any():
        raise CurrencyRiskInputError("FX quotes must be positive")
    return paired["KRW"].div(paired["USD"]).rename("usdkrw")


def preceding_fx(quotes: pd.Series, closes: pd.DatetimeIndex) -> FxAlignment:
    """Align each US close to the latest strictly earlier dated FX quote."""
    if closes.tz is None:
        raise CurrencyRiskInputError("execution closes must be timezone-aware")
    quote_days = pd.DatetimeIndex(quotes.index).tz_localize(None).normalize()
    if quote_days.has_duplicates or not quote_days.is_monotonic_increasing:
        raise CurrencyRiskInputError("FX quote dates must be unique and sorted")
    execution_days = closes.tz_convert("America/New_York").tz_localize(None).normalize()
    valid_close = np.asarray(execution_days.notna(), dtype=np.bool_)
    positions = np.full(len(closes), -1, dtype=np.int64)
    positions[valid_close] = quote_days.searchsorted(
        execution_days[valid_close], side="left"
    ) - 1
    valid = positions >= 0
    levels = np.full(len(closes), np.nan)
    source_values = np.full(
        len(closes), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"
    )
    levels[valid] = quotes.to_numpy(dtype=float)[positions[valid]]
    source_values[valid] = quote_days.to_numpy()[positions[valid]]
    source_dates = pd.DatetimeIndex(source_values)
    staleness = pd.Series(
        (execution_days - source_dates).days.astype(float),
        index=closes,
        name="fx_staleness_days",
    )
    levels_series = pd.Series(levels, index=closes, name="usdkrw")
    source_series = pd.Series(source_dates, index=closes, name="fx_source_date")
    usable = (
        valid
        & np.isfinite(levels)
        & (levels > 0)
        & (staleness.to_numpy(dtype=float) <= MAX_FX_STALENESS_DAYS)
    )
    return FxAlignment(
        levels_series.where(usable),
        source_series.where(usable),
        staleness.where(usable),
    )


def currency_panels(panel: HoldingPanel, raw_fx: pd.DataFrame) -> CurrencyPanels:
    """Create KRW labels from identical USD labels and point-in-time FX endpoints."""
    quotes = compustat_usdkrw(raw_fx)
    start_fx = preceding_fx(quotes, panel.execution)
    end_fx = preceding_fx(quotes, panel.label_end)
    ratio = end_fx.levels.to_numpy(dtype=float) / start_fx.levels.to_numpy(dtype=float)
    krw_values = (1 + panel.returns.to_numpy(dtype=float)) * ratio[:, None] - 1
    krw = HoldingPanel(
        panel.funding,
        panel.execution,
        panel.label_end,
        pd.DataFrame(krw_values, index=panel.returns.index, columns=panel.returns.columns),
    )
    return CurrencyPanels(panel, krw, start_fx, end_fx)


def common_matured_history(
    panels: CurrencyPanels,
    funding: pd.Timestamp,
    observations: int = 120,
) -> CommonCurrencyHistory:
    """Select the latest common finite labels ending strictly before funding."""
    usd = panels.usd.returns.to_numpy(dtype=float)
    krw = panels.krw.returns.to_numpy(dtype=float)
    common = (
        np.asarray(panels.usd.label_end < funding, dtype=np.bool_)
        & np.isfinite(usd).all(axis=1)
        & np.isfinite(krw).all(axis=1)
        & panels.start_fx.levels.notna().to_numpy()
        & panels.end_fx.levels.notna().to_numpy()
    )
    matured = np.flatnonzero(common)
    if len(matured) < observations:
        raise CurrencyRiskInputError(
            f"currency allocator has {len(matured)} common matured labels; "
            + f"{observations} required"
        )
    positions = matured[-observations:]
    all_probabilities = pd.DataFrame(
        1 / UNIFORM_STATES,
        index=panels.usd.returns.index,
        columns=range(UNIFORM_STATES),
    )
    selected_index = panels.usd.returns.index[positions]
    probabilities = all_probabilities.reindex(selected_index)

    def aligned_fx(alignment: FxAlignment) -> FxAlignment:
        return FxAlignment(
            alignment.levels.iloc[positions].copy(),
            alignment.source_dates.iloc[positions].copy(),
            alignment.staleness_days.iloc[positions].copy(),
        )

    start_fx = aligned_fx(panels.start_fx)
    end_fx = aligned_fx(panels.end_fx)
    start_source_days: NDArray[np.datetime64] = start_fx.source_dates.to_numpy(
        dtype="datetime64[D]"
    )
    end_source_days: NDArray[np.datetime64] = end_fx.source_dates.to_numpy(
        dtype="datetime64[D]"
    )
    staleness: Array = np.concatenate((
        start_fx.staleness_days.to_numpy(dtype=float),
        end_fx.staleness_days.to_numpy(dtype=float),
    )).astype(np.float64)
    return CommonCurrencyHistory(
        HistoryWindow(panels.usd.returns.iloc[positions].copy(), probabilities),
        HistoryWindow(panels.krw.returns.iloc[positions].copy(), probabilities.copy()),
        start_fx,
        end_fx,
        panels.usd.label_end[positions],
        funding,
        tuple(
            str(pd.Period(funding.tz_localize(None), freq="M"))
            for funding in panels.usd.funding[positions]
        ),
        str(np.min(start_source_days)),
        str(np.max(end_source_days)),
        float(np.max(staleness)),
    )


def uniform_moments(history: HistoryWindow) -> Moments:
    """Run the exact B2 estimator with uniform historical and current probabilities."""
    baseline = unconditional_moments(history.returns)
    current = np.full(UNIFORM_STATES, 1 / UNIFORM_STATES)
    return conditional_moments(history, current, baseline).mixture


def estimate_currency_risk(history: CommonCurrencyHistory) -> CurrencyRiskEstimate:
    """Hold the USD B2 mean fixed while estimating USD and KRW B2 risk."""
    usd = uniform_moments(history.usd)
    krw = uniform_moments(history.krw)
    usd_spy: pd.Series[float] = pd.Series(
        history.usd.returns["SPY"].to_numpy(dtype=float), dtype="float64"
    )
    krw_spy: pd.Series[float] = pd.Series(
        history.krw.returns["SPY"].to_numpy(dtype=float), dtype="float64"
    )
    return CurrencyRiskEstimate(
        usd.mean.copy(),
        usd.covariance,
        krw.covariance,
        0.9 * usd_spy.std(ddof=1),
        0.9 * krw_spy.std(ddof=1),
    )


def forecast_risk(weights: Array, covariance: Array) -> float:
    """Return portfolio standard deviation under one currency covariance."""
    variance = float(weights @ covariance @ weights)
    return sqrt(max(0.0, variance))
