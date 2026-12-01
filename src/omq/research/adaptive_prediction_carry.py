"""P05 actual paid cash carry in current split-adjusted share units."""

import numpy as np
import pandas as pd

from omq.research.adaptive_math import AdaptiveNumericalError, eligible_indices
from omq.research.adaptive_prediction_common import finite
from omq.research.adaptive_types import ASSETS, BONDS, AdaptiveMarketBundle, Array


def carry_indices(bundle: AdaptiveMarketBundle, position: int) -> tuple[int, ...]:
    at = bundle.native.closes[position]
    first = int(bundle.native.closes.searchsorted(at - pd.Timedelta(days=365), side="right")) - 1
    if first < 0:
        return ()
    return tuple(
        j for j in eligible_indices(bundle, position, BONDS)
        if bundle.actual_mask[first:position + 1, j].all()
    )


def paid_cash_yield(bundle: AdaptiveMarketBundle, position: int, indices: tuple[int, ...]) -> Array:
    """Include ordinary and capital-gain cash by payment, never declaration."""
    at = bundle.native.closes[position]
    start = at - pd.Timedelta(days=365)
    amounts = np.zeros(len(indices))
    for payout in bundle.payouts:
        j = ASSETS.index(payout.ticker)
        if j not in indices or not start < payout.pay_at_kst <= at:
            continue
        # Amount is expressed in the ex-date unit; a split ON ex-date has
        # already happened. Later splits divide cash per CURRENT share.
        ex = int(bundle.native.closes.searchsorted(payout.ex_at_kst, side="right"))
        multiplier = float(np.prod(bundle.share_multipliers[ex:position + 1, j]))
        if multiplier <= 0 or not np.isfinite(multiplier):
            raise AdaptiveNumericalError("P05_units", f"invalid split factor for {payout.ticker}")
        amounts[indices.index(j)] += payout.amount_usd / multiplier
    prices = finite(bundle.native.price[position, list(indices)], "P05_prices")
    if (prices <= 0).any():
        raise AdaptiveNumericalError("P05_prices", "nonpositive actual share price")
    return finite(amounts / prices, "P05_yield")


def carry_mean(bundle: AdaptiveMarketBundle, position: int, indices: tuple[int, ...]) -> Array:
    payout_yield = paid_cash_yield(bundle, position, indices)
    spy = ASSETS.index("SPY")
    usd = bundle.learning_usd[position - 251:position + 1, spy]
    krw = bundle.learning_krw[position - 251:position + 1, spy]
    fx = finite((1 + krw) / (1 + usd) - 1, "P05_FX")
    f21 = float(np.clip(21 * fx.mean(), -0.1, 0.1))
    return finite((1 + 21 / 252 * 0.85 * payout_yield) * (1 + f21) - 1, "P05_predict")
