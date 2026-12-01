"""Share-unit changes without changing cost basis or creating investment gains."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from omq.engine.native_accounting import NativeBook
from omq.engine.native_decisions import ExecutionAudit, NativePlan
from omq.engine.portfolio_dca import PortfolioMarket


def apply_share_changes(
    book: NativeBook, factors: NDArray[np.float64], market: PortfolioMarket,
    plan: NativePlan, session: int,
) -> None:
    """Apply split entitlements before fills, after pre-action dividend accrual.

    Whole-share cash-in-lieu is approximated at the action-day close without a
    discretionary trade fee, with normal settlement and pooled-basis tax.
    Actual broker cash-in-lieu prices are not observed in the market dataset.
    """
    for asset in map(int, np.flatnonzero(factors != 1)):
        factor = factors.item(asset)
        before = book.shares.item(asset)
        book.shares[asset] *= factor
        for purchase in book.purchases:
            if purchase.asset == asset:
                purchase.remaining_shares *= factor
        book.audit.append(ExecutionAudit(
            market.closes[session], "split", market.tickers[asset],
            shares=book.shares.item(asset) - before, share_multiplier=factor,
        ))
        if not plan.fractional_shares:
            fractions = np.zeros_like(book.shares)
            fractions[asset] = book.shares.item(asset) % 1
            cash_in_lieu_plan = replace(
                plan, fractional_shares=True, min_trade_usd=0, transaction_cost=0,
            )
            book.sell(fractions, market, cash_in_lieu_plan, session)
