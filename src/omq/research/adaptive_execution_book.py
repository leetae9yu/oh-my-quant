"""Causal native-book reconstruction for P22 planning."""

import numpy as np
import pandas as pd

from omq.engine.native_accounting import BasisSlice, Dividend, NativeBook, Purchase, Sale
from omq.engine.native_decisions import NativePlan, NativeSnapshot, PendingEvent
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle


class SaleBasisHistory:
    """Retain only causal pre-trade purchase slices, not replay market copies.

    PendingEvent aggregates sold provisional basis. P22 therefore remembers the
    purchases visible when it ordered each sale. Sells precede new purchases in
    sell_rebalance, so these are all possible provisional slices. Actual pending
    sale quantities determine the pooled fraction, including realized rounding
    and splits; no forecast quantity is mistaken for a real fill.
    """

    def __init__(self) -> None:
        self.before: dict[pd.Timestamp, NativeSnapshot] = {}

    def remember(self, bundle: AdaptiveMarketBundle, snapshot: NativeSnapshot) -> None:
        pending_trades = {e.trade_at_kst for e in snapshot.pending_events if e.kind == "sale"}
        self.before = {at: s for at, s in self.before.items() if at in pending_trades}
        execution = int(bundle.native.closes.searchsorted(snapshot.at_kst, side="right"))
        self.before[bundle.native.closes[execution]] = snapshot

    def slices(
        self, event: PendingEvent, bundle: AdaptiveMarketBundle,
    ) -> tuple[BasisSlice, ...]:
        if event.basis_provisional_krw == 0:
            return ()
        if event.trade_at_kst not in self.before:
            raise AdaptiveNumericalError("P22_basis", "no causal purchase history for pending sale")
        previous = self.before[event.trade_at_kst]
        asset = ASSETS.index(event.ticker)
        first = int(bundle.native.closes.searchsorted(previous.prior_close_at_kst)) + 1
        last = int(bundle.native.closes.searchsorted(event.trade_at_kst)) + 1
        multiplier = float(np.prod(bundle.share_multipliers[first:last, asset]))
        fraction = event.shares / (previous.shares[event.ticker] * multiplier)
        slices = tuple(
            BasisSlice(p.due_at_kst, p.amount_usd * fraction,
                       p.basis_provisional_krw / p.amount_usd)
            for p in previous.pending_events
            if p.kind == "purchase" and p.ticker == event.ticker
            and p.due_at_kst > event.trade_at_kst and p.amount_usd > 0
        )
        basis = sum(p.usd * p.known_fx for p in slices)
        if not np.isclose(basis, event.basis_provisional_krw, atol=1e-6, rtol=1e-10):
            raise AdaptiveNumericalError("P22_basis", "pending pooled slices do not reconcile")
        return slices


def shadow_book(
    snapshot: NativeSnapshot, bundle: AdaptiveMarketBundle, history: SaleBasisHistory,
    plan: NativePlan,
) -> NativeBook:
    book = NativeBook.empty(len(ASSETS))
    book.shares[:] = [snapshot.shares[t] for t in ASSETS]
    book.basis[:] = [snapshot.basis_finalized_krw[t] for t in ASSETS]
    book.receivable[:] = [snapshot.receivable_usd[t] for t in ASSETS]
    book.krw, book.usd = snapshot.spendable_krw, snapshot.spendable_usd
    book.reserve = snapshot.tax_reserve_krw
    book.annual_gains = dict(snapshot.realized_gain_by_year_krw)
    book.annual_tax = dict(snapshot.capital_gains_tax_by_year_krw)
    book.annual_dividends = dict(snapshot.gross_dividends_by_year_krw)
    # G/SPY/IAU have no registered mandatory cash blocks. A foreign policy's
    # snapshot must not silently grant access to protected sale proceeds.
    if snapshot.blocked_usd:
        raise AdaptiveNumericalError("P22_scope", "unexpected blocked non-anchor proceeds")
    for event in snapshot.pending_events:
        asset = ASSETS.index(event.ticker)
        match event.kind:
            case "purchase":
                if event.amount_usd:
                    book.purchases.append(Purchase(
                        asset, event.trade_at_kst, event.due_at_kst,
                        event.amount_usd, event.shares,
                        event.basis_provisional_krw / event.amount_usd,
                    ))
            case "sale":
                book.sales.append(Sale(
                    asset, event.trade_at_kst, event.due_at_kst, event.amount_usd,
                    event.shares, event.basis_finalized_krw,
                    history.slices(event, bundle), False,
                ))
            case "dividend":
                book.dividends.append(Dividend(
                    asset, event.trade_at_kst, event.due_at_kst,
                    event.amount_usd / (1 - plan.us_dividend_withholding), event.amount_usd,
                ))
    return book
