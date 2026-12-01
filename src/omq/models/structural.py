"""Closed-form daily total returns for ETFs whose economics are mechanical.

Inputs are aligned daily arrays; yields are decimals (0.05 = 5%) observed at
each close, `dt` is calendar years since the previous close. Each function
returns the return from close t-1 to close t, so element 0 is undefined (NaN).
"""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def bill_return(yield_3m: Array, dt: Array, fee: float) -> Array:
    """T-bill fund: accrue yesterday's discount yield net of the expense ratio."""
    out = np.full_like(yield_3m, np.nan)
    out[1:] = (yield_3m[:-1] - fee) * dt[1:]
    return out


def par_bond_price(coupon: Array, yield_now: Array, maturity: Array | float) -> Array:
    """Price per 1 face of a semiannual bond with `maturity` years left.

    Uses the annuity factor's zero-yield limit (2 * maturity periods) so a
    yield at the 0% floor prices the bond at 1 + coupon * maturity.
    """
    periods = 2 * maturity
    discount = (1 + yield_now / 2) ** (-periods)
    small = np.abs(yield_now) < 1e-9
    safe = np.where(small, 1.0, yield_now)
    annuity = np.where(small, periods / 2, (1 - discount) / safe)
    return coupon * annuity + discount


def bond_fund_return(
    yield_long: Array, dt: Array, fee: float, maturity: float = 20.0,
) -> Array:
    """Constant-maturity bond fund, fully repriced at each close.

    Yesterday the fund held a par bond (coupon = yesterday's yield). Today it
    is revalued at today's yield after aging by dt, earns the accrued coupon,
    and pays the expense ratio. Duration and convexity emerge from the full
    repricing instead of a Taylor approximation.
    """
    out = np.full_like(yield_long, np.nan)
    coupon = yield_long[:-1]
    price = par_bond_price(coupon, yield_long[1:], maturity - dt[1:])
    out[1:] = price - 1 + (coupon - fee) * dt[1:]
    return out


def leveraged_return(
    underlying: Array, short_rate: Array, dt: Array,
    leverage: float, fee: float, spread: float,
) -> Array:
    """Daily-reset leveraged fund financed at the short rate plus a spread.

    r_t = L * u_t - (L - 1) * (y_{t-1} + spread) * dt_t - fee * dt_t.
    The volatility drag of daily resetting emerges from compounding r_t.
    """
    out = np.full_like(underlying, np.nan)
    financing = (leverage - 1) * (short_rate[:-1] + spread) * dt[1:]
    out[1:] = leverage * underlying[1:] - financing - fee * dt[1:]
    return out


def fit_growth_spread(
    actual: Array, underlying: Array, short_rate: Array, dt: Array,
    leverage: float, fee: float,
) -> float:
    """Annual spread making modeled and observed cumulative log growth equal.

    Matching compounded growth (not daily least squares) is robust to the
    close-price noise of the ETF around its NAV, which is what DCA sees.
    """
    base = leveraged_return(underlying, short_rate, dt, leverage, fee, 0.0)
    mask = np.isfinite(actual) & np.isfinite(base)
    gap = np.log1p(base[mask]).sum() - np.log1p(actual[mask]).sum()
    return float(gap / ((leverage - 1) * dt[mask].sum()))
