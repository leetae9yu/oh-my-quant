"""Sizing of the one-shot contribution action, using decision-time marks only."""

import numpy as np
from numpy.typing import NDArray

from omq.engine.native_accounting import NativeBook
from omq.engine.native_decisions import (
    NativeBuyOnly, NativeLedgerError, NativePlan, NativeSnapshot,
)
from omq.engine.portfolio_dca import PortfolioMarket


def contribution_allocation(
    action: NativeBuyOnly, snapshot: NativeSnapshot, book: NativeBook,
    market: PortfolioMarket, plan: NativePlan, committed_usd: float,
) -> NDArray[np.float64]:
    """Size anchor deficits with an inclusive KRW budget and preserve paid DRIP."""
    anchor = np.array([action.security_weights.get(t, 0.0) for t in market.tickers])
    upper = np.array([action.upper_weights.get(t, 0.0) for t in market.tickers])
    if (
        set(action.security_weights) - set(market.tickers)
        or set(action.upper_weights) - set(market.tickers)
        or not np.isfinite(anchor).all() or not np.isfinite(upper).all()
        or (anchor < 0).any() or (upper < anchor).any() or (upper > 1).any()
        or anchor.sum() > 1 + 1e-9
        or not np.isfinite(action.max_buy_krw) or action.max_buy_krw < 0
    ):
        raise NativeLedgerError("invalid_buy_only", "Invalid anchors, caps or budget", snapshot.at_kst)
    fx = snapshot.fx_known_krw_per_usd
    held = np.array([
        snapshot.shares[t] * snapshot.prices_usd[t] + snapshot.receivable_usd[t]
        if np.isfinite(snapshot.prices_usd[t]) else 0.0 for t in market.tickers
    ])
    deficit: NDArray[np.float64] = np.maximum(anchor * snapshot.nav_krw / fx - held, 0.0)
    capacity: NDArray[np.float64] = np.maximum(upper * snapshot.nav_krw / fx - held, 0.0)
    desired = float(deficit.sum())
    if desired == 0:
        return np.zeros_like(deficit)
    # Dollars used directly cost known FX; newly converted dollars cost the
    # actual conservative conversion quote plus spread. Both include buy fees.
    direct = min(max(0.0, book.spendable_usd - committed_usd), action.max_buy_krw / fx)
    quote = snapshot.fx_quote_krw_per_usd * (1 + plan.fx_spread)
    conversion = min(
        book.krw, max(0.0, action.max_buy_krw - direct * fx),
    )
    allocation: NDArray[np.float64] = np.minimum(
        (direct + conversion / quote) * deficit / desired, capacity,
    )
    conversion = max(0.0, float(allocation.sum()) - direct) * quote
    book.to_usd(conversion, snapshot.fx_quote_krw_per_usd, snapshot.at_kst, plan)
    return allocation
