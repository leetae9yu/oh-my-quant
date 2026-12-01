"""Opt-in execution constraints, never model signals or extra deposits."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.engine.native_decisions import ExecutionAudit, NativeLedgerError, NativeSnapshot


@dataclass(frozen=True, slots=True)
class NativeBuyRestriction:
    """Map only new purchases when settled account collateral is insufficient."""

    ticker: str
    substitute: str
    minimum_collateral_krw: float = 10_000_000
    settled_security_credit: float = 0.7


@dataclass(frozen=True, slots=True)
class NativeMandatoryExit:
    """Sell only ticker at the first close strictly after the announced decision.

    The inclusive buy block also protects net sale proceeds as USD cash.
    Example XLF: decision_at_kst=2016-09-07 09:00 Asia/Seoul;
    buy_block_through_kst=2016-09-24 12:59:59.999999999 Asia/Seoul
    (the end of the US 2016-09-23 calendar date). No XLRE is synthesized.
    """

    ticker: str
    decision_at_kst: pd.Timestamp
    buy_block_through_kst: pd.Timestamp


def settled_collateral_krw(
    snapshot: NativeSnapshot, security_credit: float = 0.7,
    *, committed_usd: float = 0.0,
) -> float:
    """Known free cash plus credited settled ETF value, including held QLD.

    Snapshot cash already excludes tax reserves, blocked sale cash and pending
    proceeds. Deduct pending *shares*, not basis, to exclude provisional buys.
    No leverage/loan facility exists. ``committed_usd`` excludes outstanding
    orders when checking an intervening mechanical purchase.
    """
    settled = dict(snapshot.shares)
    for event in snapshot.pending_events:
        if event.kind == "purchase":
            settled[event.ticker] -= event.shares
    securities = sum(
        max(0.0, quantity) * snapshot.prices_usd[ticker]
        for ticker, quantity in settled.items()
        if isfinite(snapshot.prices_usd[ticker])
    )
    return snapshot.spendable_krw + snapshot.fx_known_krw_per_usd * (
        max(0.0, snapshot.spendable_usd - committed_usd) + security_credit * securities
    )


def validate_constraints(
    tickers: tuple[str, ...], restrictions: tuple[NativeBuyRestriction, ...],
    exits: tuple[NativeMandatoryExit, ...],
) -> None:
    sources = {r.ticker for r in restrictions}
    if len(sources) != len(restrictions):
        raise NativeLedgerError("invalid_constraints", "Duplicate purchase restrictions")
    for rule in restrictions:
        if (
            rule.ticker not in tickers or rule.substitute not in tickers
            or rule.substitute in sources
            or not isfinite(rule.minimum_collateral_krw) or rule.minimum_collateral_krw < 0
            or not isfinite(rule.settled_security_credit)
            or not 0 <= rule.settled_security_credit <= 1
        ):
            raise NativeLedgerError("invalid_constraints", "Invalid purchase restriction")
    for event in exits:
        if (
            event.ticker not in tickers
            or pd.isna(event.decision_at_kst) or pd.isna(event.buy_block_through_kst)
            or event.decision_at_kst.tzinfo is None
            or event.buy_block_through_kst.tzinfo is None
            or event.buy_block_through_kst <= event.decision_at_kst
        ):
            raise NativeLedgerError("invalid_constraints", "Invalid mandatory exit")


def restrict_buys(
    allocation: NDArray[np.float64], snapshot: NativeSnapshot,
    restrictions: tuple[NativeBuyRestriction, ...], blocked: tuple[str, ...],
    audit: list[ExecutionAudit], *, committed_usd: float = 0.0,
) -> NDArray[np.float64]:
    """Apply a fixed mapping or leave blocked dollars in cash; never rescale."""
    result = allocation.copy()
    tickers = tuple(snapshot.shares)
    for rule in restrictions:
        asset = tickers.index(rule.ticker)
        amount = result.item(asset)
        if amount <= 0 or rule.ticker in blocked:
            continue
        collateral = settled_collateral_krw(
            snapshot, rule.settled_security_credit, committed_usd=committed_usd,
        )
        if collateral < rule.minimum_collateral_krw:
            result[asset] = 0.0
            result[tickers.index(rule.substitute)] += amount
            audit.append(ExecutionAudit(
                snapshot.at_kst, "buy_restriction", rule.ticker,
                amount_usd=amount, amount_krw=collateral, substitute=rule.substitute,
            ))
    for ticker in blocked:
        asset = tickers.index(ticker)
        amount = result.item(asset)
        if amount > 0:
            result[asset] = 0.0
            audit.append(ExecutionAudit(
                snapshot.at_kst, "buy_restriction", ticker, amount_usd=amount,
            ))
    return result
