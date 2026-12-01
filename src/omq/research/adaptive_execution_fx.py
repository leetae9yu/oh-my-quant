"""P23 market-only monthly AR fits, shared without sharing account tranches."""

from dataclasses import dataclass
from functools import lru_cache
from math import expm1, isfinite

import numpy as np
import pandas as pd

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_prediction_common import monthly_fits
from omq.research.adaptive_types import ASSETS, GROWTH, AdaptiveMarketBundle, Array


@dataclass(frozen=True, slots=True)
class FXFit:
    fit_at_kst: pd.Timestamp
    active_at_kst: pd.Timestamp
    observations: int
    phi: float
    intercept: float
    variance: float


@dataclass(frozen=True, slots=True)
class ExecutionPreparation:
    """Read-only market statistics only; safe across rolling treatment/controls.

    The two-entry fit cache is keyed by immutable close timestamps and conservative
    FX observations, not account identity. It never retains snapshots, tranches,
    holdings, chosen actions, or tax state. A factory call always makes new policy
    state even when this object is reused.
    """

    log_fx: Array
    fits: tuple[FXFit, ...]


@lru_cache(maxsize=2)
def _prepare_fx(closes: tuple[pd.Timestamp, ...], levels: tuple[float, ...]) -> ExecutionPreparation:
    dates = pd.DatetimeIndex(closes)
    log_fx = np.array(levels, dtype=np.float64)
    fits: list[FXFit] = []
    for activation, at in monthly_fits(dates).items():
        available = log_fx[dates < at]
        observed = available[np.isfinite(available)][-756:]
        if len(observed) < 504:
            continue
        x, y = observed[:-1], observed[1:]
        dx, dy = x - x.mean(), y - y.mean()
        denominator = float(dx @ dx)
        phi = float(np.clip(dx @ dy / denominator, 0, 0.995)) if denominator > 0 else 0.0
        intercept = float(np.mean(y - phi * x))
        variance = float(np.var(y - intercept - phi * x))
        fits.append(FXFit(at, dates[activation], len(observed), phi, intercept, variance))
    log_fx.setflags(write=False)
    return ExecutionPreparation(log_fx, tuple(fits))


def prepare_execution_market(bundle: AdaptiveMarketBundle) -> ExecutionPreparation:
    """Align FX exactly like the registered learning adapter (strict prior day)."""
    native = bundle.native
    quote_dates = pd.DatetimeIndex(native.fx_index, tz="UTC").tz_convert("America/New_York")
    quote_days = quote_dates.tz_localize(None).to_numpy(dtype="datetime64[D]")
    us_days = native.closes.tz_convert("America/New_York").tz_localize(None).to_numpy(dtype="datetime64[D]")
    locations = np.searchsorted(quote_days, us_days, side="left") - 1
    good = locations >= 0
    good[good] &= us_days[good] - quote_days[locations[good]] <= np.timedelta64(7, "D")
    levels = np.full(len(native.closes), np.nan)
    levels[good] = np.log(native.fx_values[locations[good]])
    # A stable sentinel makes missing-value keys reusable (NaN != NaN).
    key = tuple(levels.item(i) if isfinite(levels.item(i)) else -np.inf for i in range(len(levels)))
    return _prepare_fx(tuple(native.closes), key)


def forecast(
    preparation: ExecutionPreparation, bundle: AdaptiveMarketBundle, index: int,
) -> tuple[FXFit, float, float] | None:
    eligible = [fit for fit in preparation.fits if fit.active_at_kst <= bundle.native.closes[index]]
    if not eligible:
        return None
    fit = eligible[-1]
    x = preparation.log_fx.item(index)
    if not isfinite(x):
        raise AdaptiveNumericalError("P23_FX", "missing current conservative FX")
    powers = fit.phi ** np.arange(21)
    mean = fit.phi ** 21 * x + fit.intercept * float(powers.sum())
    variance = fit.variance * float((powers * powers).sum())
    f = expm1(mean - x + 0.5 * variance)
    usd = bundle.learning_usd[index - 251:index + 1, [ASSETS.index(t) for t in GROWTH]]
    if usd.shape[0] != 252 or not np.isfinite(usd).all() or not np.isfinite(f):
        raise AdaptiveNumericalError("P23_opportunity", "missing USD history or nonfinite forecast")
    b = max(0.0, float(np.array([0.6, 0.2, 0.2]) @ (0.5 * 21 * usd.mean(axis=0))))
    return fit, f, b
