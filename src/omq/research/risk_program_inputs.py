"""Shared causal inputs for A1-A3/B1-B3 and downstream C-D integration.

The cache record contains only labels whose execution-close end is strictly
before its funding timestamp. Array order is always SPY, QQQ, GLD, BIL.
"""

from dataclasses import dataclass
from hashlib import sha256
from typing import Final, override

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
from numpy.typing import NDArray

from omq.research.conditional_inputs import HoldingPanel
from omq.research.conditional_moments import unconditional_moments
from omq.research.currency_risk import (
    CommonCurrencyHistory,
    common_matured_history,
    currency_panels,
)
from omq.research.risk_program_scenarios import (
    empirical_es_loss,
    gaussian_scenarios,
    moment_match,
)

Array = NDArray[np.float64]
ASSETS: Final = ("SPY", "QQQ", "GLD", "BIL")
OBSERVATIONS: Final = 120
CALIBRATION_START: Final = pd.Period("1985-01", freq="M")
CALIBRATION_END: Final = pd.Period("1999-12", freq="M")
SCHEDULE_START: Final = pd.Period("2000-01", freq="M")
SCHEDULE_END: Final = pd.Period("2025-12", freq="M")


@dataclass(frozen=True, slots=True)
class RiskProgramInputError(Exception):
    decision_month: str
    detail: str

    @override
    def __str__(self) -> str:
        return f"{self.decision_month}: {self.detail}"


@dataclass(frozen=True, slots=True)
class SpyRiskCaps:
    usd_volatility: float
    usd_es_loss: float
    krw_volatility: float
    krw_es_loss: float


@dataclass(frozen=True, slots=True)
class RiskProgramInput:
    decision_month: str
    funding: pd.Timestamp
    label_end_cutoff: pd.Timestamp
    mean_usd: Array
    cov_usd: Array
    historical_usd120x4: Array
    historical_fx120: Array
    mean_krw: Array
    cov_krw: Array
    scenarios_krw: Array
    scenarios_usd_empirical: Array
    scenarios_usd_gaussian: Array
    spy_risk_caps: SpyRiskCaps
    historical_label_ends: tuple[str, ...]
    historical_fx_start_quotes: tuple[str, ...]
    historical_fx_end_quotes: tuple[str, ...]
    gaussian_seed: int


@dataclass(frozen=True, slots=True)
class RiskProgramInputCache:
    assets: tuple[str, ...]
    static_gate_rates: Array
    records: tuple[RiskProgramInput, ...]


def _asset_values(frame: pd.DataFrame, month: str) -> Array:
    positions = frame.columns.get_indexer(pd.Index(ASSETS))
    if (positions < 0).any():
        raise RiskProgramInputError(month, "holding panel lacks required assets")
    values = frame.iloc[:, positions].to_numpy(dtype=float)
    if values.shape != (OBSERVATIONS, len(ASSETS)) or not np.isfinite(values).all():
        raise RiskProgramInputError(month, "history must be finite 120x4")
    return values


def trailing_excess_signals(history: Array) -> Array:
    """Return three 12-label own-minus-BIL compounded-return signs."""
    if history.ndim != 2 or history.shape[1] != len(ASSETS) or len(history) < 12:
        raise RiskProgramInputError("unknown", "trend history must be at least 12x4")
    recent = history[-12:]
    risky_growth = np.prod(1 + recent[:, :3], axis=0)
    bil_growth = float(np.prod(1 + recent[:, 3]))
    return np.asarray(risky_growth > bil_growth, dtype=np.float64)


def calibrate_static_gates(panel: HoldingPanel) -> Array:
    """Freeze 1985-1999 average 12-label signals without later observations."""
    signals: list[Array] = []
    for funding in panel.funding:
        month = pd.Period(funding.tz_localize(None), freq="M")
        if month < CALIBRATION_START or month > CALIBRATION_END:
            continue
        matured = np.flatnonzero(np.asarray(panel.label_end < funding, dtype=np.bool_))
        if len(matured) < 12:
            continue
        history = panel.returns.iloc[matured[-12:]].loc[:, list(ASSETS)]
        values = history.to_numpy(dtype=float)
        if np.isfinite(values).all():
            signals.append(trailing_excess_signals(values))
    if not signals:
        raise RiskProgramInputError("1985-1999", "static gate calibration is empty")
    return np.mean(np.vstack(signals), axis=0)


def _seed(month: str) -> int:
    return int.from_bytes(
        sha256(f"risk-program-gaussian|{month}".encode()).digest()[:8], "little"
    )


def _quote_dates(history: CommonCurrencyHistory) -> tuple[tuple[str, ...], tuple[str, ...]]:
    start = tuple(pd.Timestamp(value).isoformat() for value in history.start_fx.source_dates)
    end = tuple(pd.Timestamp(value).isoformat() for value in history.end_fx.source_dates)
    return start, end


def build_input_record(history: CommonCurrencyHistory) -> RiskProgramInput:
    """Convert one common matured history into the shared immutable record."""
    month = str(pd.Period(history.funding.tz_localize(None), freq="M"))
    usd = _asset_values(history.usd.returns, month)
    krw = _asset_values(history.krw.returns, month)
    usd_moments = unconditional_moments(
        pd.DataFrame(usd, columns=list(ASSETS))
    )
    krw_moments = unconditional_moments(
        pd.DataFrame(krw, columns=list(ASSETS))
    )
    seed = _seed(month)
    empirical = moment_match(usd, usd_moments.mean, usd_moments.covariance)
    gaussian = gaussian_scenarios(
        OBSERVATIONS, usd_moments.mean, usd_moments.covariance, seed=seed
    )
    krw_scenarios = moment_match(krw, krw_moments.mean, krw_moments.covariance)
    fx = (
        history.end_fx.levels.to_numpy(dtype=float)
        / history.start_fx.levels.to_numpy(dtype=float)
        - 1
    )
    label_ends = tuple(pd.Timestamp(value).isoformat() for value in history.label_end)
    cutoff = history.label_end.max()
    if not cutoff < history.funding:
        raise RiskProgramInputError(month, "label cutoff is not before funding")
    start_quotes, end_quotes = _quote_dates(history)
    return RiskProgramInput(
        month,
        history.funding,
        cutoff,
        usd_moments.mean,
        usd_moments.covariance,
        usd,
        np.asarray(fx, dtype=np.float64),
        krw_moments.mean,
        krw_moments.covariance,
        krw_scenarios,
        empirical,
        gaussian,
        SpyRiskCaps(
            0.9 * float(np.std(usd[:, 0], ddof=1)),
            0.9 * empirical_es_loss(usd[:, 0]),
            0.9 * float(np.std(krw[:, 0], ddof=1)),
            0.9 * empirical_es_loss(krw[:, 0]),
        ),
        label_ends,
        start_quotes,
        end_quotes,
        seed,
    )


def build_input_cache(
    panel: HoldingPanel,
    raw_fx: pd.DataFrame,
) -> RiskProgramInputCache:
    """Build shared causal records without running any allocation or backtest."""
    panels = currency_panels(panel, raw_fx)
    records: list[RiskProgramInput] = []
    for funding in panel.funding:
        month = pd.Period(funding.tz_localize(None), freq="M")
        if month < SCHEDULE_START or month > SCHEDULE_END:
            continue
        history = common_matured_history(panels, funding, OBSERVATIONS)
        records.append(build_input_record(history))
    expected = len(pd.period_range(SCHEDULE_START, SCHEDULE_END, freq="M"))
    if len(records) != expected:
        raise RiskProgramInputError(
            f"{SCHEDULE_START}:{SCHEDULE_END}",
            f"cache has {len(records)} records; expected {expected}",
        )
    return RiskProgramInputCache(
        ASSETS,
        calibrate_static_gates(panel),
        tuple(records),
    )
