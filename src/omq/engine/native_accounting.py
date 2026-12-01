"""Mutable mixed-currency book; only immutable projections reach policies."""

from dataclasses import dataclass, field
from math import floor

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.engine.native_decisions import (
    ExecutionAudit, NativeLedgerError, NativePlan, PendingEvent,
)
from omq.engine.portfolio_dca import PortfolioMarket, _fx_asof, _settlement


@dataclass(slots=True)
class Purchase:
    asset: int
    trade: pd.Timestamp
    settle: pd.Timestamp
    remaining_usd: float
    remaining_shares: float
    known_fx: float


@dataclass(frozen=True, slots=True)
class BasisSlice:
    settle: pd.Timestamp
    usd: float
    known_fx: float


@dataclass(frozen=True, slots=True)
class Sale:
    asset: int
    trade: pd.Timestamp
    settle: pd.Timestamp
    usd: float
    shares: float
    finalized_basis: float
    provisional_basis: tuple[BasisSlice, ...]
    terminal: bool
    cash_block_through: pd.Timestamp | None = None


@dataclass(frozen=True, slots=True)
class Dividend:
    asset: int
    ex: pd.Timestamp
    pay: pd.Timestamp
    gross_usd: float
    net_usd: float


@dataclass(slots=True)
class NativeBook:
    """Per-run accumulator, intentionally mutable; no shared policy state.

    Purchased shares are owned at trade, cash is debited once at trade, and
    settlement finalizes basis only. Pending sale dollars replace sold shares
    in NAV and become spendable strictly after the settlement close. Tax
    reserves are real KRW with an equal liability, excluded from risk NAV.
    """

    shares: NDArray[np.float64]
    basis: NDArray[np.float64]
    receivable: NDArray[np.float64]
    krw: float = 0.0
    usd: float = 0.0
    reserve: float = 0.0
    purchases: list[Purchase] = field(default_factory=list)
    sales: list[Sale] = field(default_factory=list)
    dividends: list[Dividend] = field(default_factory=list)
    annual_gains: dict[int, float] = field(default_factory=dict)
    annual_tax: dict[int, float] = field(default_factory=dict)
    annual_dividends: dict[int, float] = field(default_factory=dict)
    audit: list[ExecutionAudit] = field(default_factory=list)
    interim_proceeds: float = 0.0
    terminal_proceeds: float = 0.0
    cash_blocks: dict[pd.Timestamp, float] = field(default_factory=dict)

    @property
    def blocked_usd(self) -> float:
        return sum(self.cash_blocks.values())

    @property
    def spendable_usd(self) -> float:
        return self.usd - self.blocked_usd

    @classmethod
    def empty(cls, count: int) -> "NativeBook":
        return cls(np.zeros(count), np.zeros(count), np.zeros(count))

    def nav(self, price: NDArray[np.float64], fx: float) -> float:
        return self.krw + fx * (
            float(np.nansum(self.shares * price) + self.receivable.sum())
            + self.usd + sum(sale.usd for sale in self.sales)
        )

    def provisional(self) -> NDArray[np.float64]:
        amounts = np.zeros_like(self.basis)
        for purchase in self.purchases:
            amounts[purchase.asset] += purchase.remaining_usd * purchase.known_fx
        return amounts

    def events(self, tickers: tuple[str, ...]) -> tuple[PendingEvent, ...]:
        return tuple([
            PendingEvent(
                "purchase", p.trade, p.settle, tickers[p.asset], p.remaining_usd,
                p.remaining_shares, basis_provisional_krw=p.remaining_usd * p.known_fx,
            ) for p in self.purchases
        ] + [
            PendingEvent(
                "sale", s.trade, s.settle, tickers[s.asset], s.usd, s.shares,
                s.finalized_basis, sum(b.usd * b.known_fx for b in s.provisional_basis),
            ) for s in self.sales
        ] + [
            PendingEvent("dividend", d.ex, d.pay, tickers[d.asset], d.net_usd)
            for d in self.dividends
        ])

    def to_usd(self, krw: float, fx: float, at: pd.Timestamp, plan: NativePlan) -> None:
        if krw <= 0:
            return
        if krw > self.krw + 1e-7:
            raise NativeLedgerError("cash_shortfall", "KRW conversion exceeds cash", at)
        usd = krw / (fx * (1 + plan.fx_spread))
        self.krw -= krw
        self.usd += usd
        self.audit.append(ExecutionAudit(
            at, "krw_to_usd", amount_krw=krw, amount_usd=usd,
            fee_krw=krw - usd * fx,
        ))

    def to_krw(self, usd: float, fx: float, at: pd.Timestamp, plan: NativePlan) -> None:
        if usd <= 0:
            return
        if usd > self.spendable_usd + 1e-7:
            raise NativeLedgerError("cash_shortfall", "USD conversion exceeds cash", at)
        krw = usd * fx * (1 - plan.fx_spread)
        self.usd -= usd
        self.krw += krw
        self.audit.append(ExecutionAudit(
            at, "usd_to_krw", amount_krw=krw, amount_usd=usd,
            fee_krw=usd * fx - krw,
        ))

    def buy(
        self, allocation: NDArray[np.float64], market: PortfolioMarket,
        plan: NativePlan, t: int,
    ) -> None:
        spend = float(allocation.sum())
        if spend > self.spendable_usd + 1e-7:
            raise NativeLedgerError("cash_shortfall", "Purchase exceeds settled USD", market.closes[t])
        prices = np.asarray(market.price, dtype=np.float64)
        for asset in map(int, np.flatnonzero(allocation > 1e-12)):
            price = prices.item(t, asset)
            if not np.isfinite(price) or price <= 0:
                raise NativeLedgerError("unlisted", market.tickers[asset], market.closes[t])
            usd = allocation.item(asset)
            quantity = usd / (1 + plan.transaction_cost) / price
            if not plan.fractional_shares:
                quantity = float(floor(quantity))
                usd = quantity * price * (1 + plan.transaction_cost)
            if quantity <= 0 or quantity * price < plan.min_trade_usd:
                continue
            self.shares[asset] += quantity
            self.usd -= usd
            settle = _settlement(market, t)
            self.purchases.append(Purchase(
                asset, market.closes[t], settle, usd, quantity,
                _fx_asof(market, market.closes[t]),
            ))
            self.audit.append(ExecutionAudit(
                market.closes[t], "buy", market.tickers[asset], amount_usd=usd,
                shares=quantity, fee_usd=usd - quantity * price, due_at_kst=settle,
            ))

    def sell(
        self, quantities: NDArray[np.float64], market: PortfolioMarket,
        plan: NativePlan, t: int, *, terminal: bool = False,
        mandatory: bool = False, cash_block_through: pd.Timestamp | None = None,
    ) -> None:
        prices = np.asarray(market.price, dtype=np.float64)
        for asset in map(int, np.flatnonzero(quantities > (0.0 if mandatory else 1e-12))):
            quantity = min(quantities.item(asset), self.shares.item(asset))
            price = prices.item(t, asset)
            if not np.isfinite(price) or price <= 0:
                raise NativeLedgerError("unlisted", market.tickers[asset], market.closes[t])
            if not plan.fractional_shares and not mandatory:
                quantity = float(floor(quantity))
            if quantity <= 0 or (
                not terminal and not mandatory and quantity * price < plan.min_trade_usd
            ):
                continue
            fraction = quantity / self.shares.item(asset)
            removed = self.basis.item(asset) * fraction
            self.basis[asset] -= removed
            parts: list[BasisSlice] = []
            for purchase in self.purchases:
                if purchase.asset == asset:
                    amount = purchase.remaining_usd * fraction
                    parts.append(BasisSlice(purchase.settle, amount, purchase.known_fx))
                    purchase.remaining_usd -= amount
                    purchase.remaining_shares *= 1 - fraction
            self.shares[asset] -= quantity
            gross = quantity * price
            sale = Sale(
                asset, market.closes[t], _settlement(market, t),
                gross * (1 - plan.transaction_cost), quantity, removed,
                tuple(parts), terminal, cash_block_through,
            )
            self.sales.append(sale)
            self.audit.append(ExecutionAudit(
                sale.trade, "sell", market.tickers[asset], amount_usd=sale.usd,
                shares=quantity, fee_usd=gross * plan.transaction_cost,
                basis_krw=removed + sum(p.usd * p.known_fx for p in parts),
                due_at_kst=sale.settle, mandatory=mandatory,
            ))

    def advance(
        self, market: PortfolioMarket, plan: NativePlan, at: pd.Timestamp,
        *, terminal: bool = False,
    ) -> NDArray[np.float64]:
        """Post only known events; return newly paid dividend dollars by asset.

        Sales at ``at`` remain pending until the next observation, matching the
        legacy close-availability convention. Terminal settlement includes the
        final close itself. Same-timestamp sales net before reserving tax.
        """
        for through in list(self.cash_blocks):
            if terminal or at > through:
                del self.cash_blocks[through]
        for purchase in list(self.purchases):
            if purchase.settle > at:
                continue
            amount = purchase.remaining_usd * _fx_asof(market, purchase.settle)
            self.basis[purchase.asset] += amount
            self.purchases.remove(purchase)
            self.audit.append(ExecutionAudit(
                purchase.settle, "purchase_settlement", market.tickers[purchase.asset],
                basis_krw=amount,
            ))
        matured = [s for s in self.sales if s.settle < at or (terminal and s.settle == at)]
        for settle in sorted({s.settle for s in matured}):
            fx = _fx_asof(market, settle)
            year = settle.tz_convert("America/New_York").year
            for sale in [s for s in matured if s.settle == settle]:
                removed = sale.finalized_basis + sum(
                    p.usd * _fx_asof(market, p.settle) for p in sale.provisional_basis
                )
                self.annual_gains[year] = (
                    self.annual_gains.get(year, 0.0) + sale.usd * fx - removed
                )
                self.usd += sale.usd
                through = sale.cash_block_through
                if through is not None and at <= through and not terminal:
                    self.cash_blocks[through] = self.cash_blocks.get(through, 0.0) + sale.usd
                if sale.terminal:
                    self.terminal_proceeds += sale.usd * fx
                else:
                    self.interim_proceeds += sale.usd * fx
                self.sales.remove(sale)
                self.audit.append(ExecutionAudit(
                    settle, "sale_settlement", market.tickers[sale.asset],
                    amount_usd=sale.usd, amount_krw=sale.usd * fx, basis_krw=removed,
                ))
            tax = max(0.0, self.annual_gains[year] - plan.annual_gain_exemption_krw)
            tax *= plan.capital_gains_rate
            change = tax - self.annual_tax.get(year, 0.0)
            self.annual_tax[year] = tax
            # At the final settlement, pay CGT after converting terminal USD,
            # as legacy does. No needless KRW->USD round trip for final refunds.
            if terminal:
                continue
            if change > self.krw:
                required = (change - self.krw) / (fx * (1 - plan.fx_spread))
                # Compulsory tax may use protected proceeds, but discretionary
                # conversions/purchases never may. No loan or external deposit.
                shortfall = max(0.0, required - self.spendable_usd)
                for through in sorted(self.cash_blocks):
                    used = min(shortfall, self.cash_blocks[through])
                    self.cash_blocks[through] -= used
                    shortfall -= used
                self.to_krw(required, fx, settle, plan)
            self.krw -= change
            self.reserve += change
            self.audit.append(ExecutionAudit(settle, "tax_reserve", amount_krw=change))
        paid = np.zeros_like(self.shares)
        for dividend in list(self.dividends):
            if dividend.pay > at:
                continue
            fx = _fx_asof(market, dividend.pay)
            year = dividend.pay.tz_convert("America/New_York").year
            self.annual_dividends[year] = (
                self.annual_dividends.get(year, 0.0) + dividend.gross_usd * fx
            )
            self.receivable[dividend.asset] -= dividend.net_usd
            self.usd += dividend.net_usd
            paid[dividend.asset] += dividend.net_usd
            self.dividends.remove(dividend)
            self.audit.append(ExecutionAudit(
                dividend.pay, "dividend", market.tickers[dividend.asset],
                amount_usd=dividend.net_usd, amount_krw=dividend.gross_usd * fx,
            ))
        return paid
