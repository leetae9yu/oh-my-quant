"""Immutable, causal boundary for the native monthly execution engine.

By default policies receive one snapshot after each original KRW deposit, at
09:00 KST, before conversion or execution. Explicit decision dates replace
that callback calendar, not the monthly funding calendar. No future quote or unsettled
settlement-FX basis crosses this boundary. A factory must create a fresh policy
for each cohort/window/accounting run; external signal providers must themselves
honor ``snapshot.at_kst``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Protocol, override, runtime_checkable

import pandas as pd

from omq.engine.portfolio_dca import Rebalance


@dataclass(slots=True)
class NativeLedgerError(ValueError):
    code: str
    detail: str
    at_kst: pd.Timestamp | None = None

    @override
    def __str__(self) -> str:
        return f"{self.code}: {self.detail}" + (
            f" at {self.at_kst}" if self.at_kst is not None else ""
        )


def frozen_map[K, V](values: Mapping[K, V]) -> Mapping[K, V]:
    """Copy before freezing; callers cannot mutate a retained source mapping."""
    return MappingProxyType(dict(values))


@dataclass(frozen=True, slots=True)
class NativePlan:
    """Monthly funding with optional, timezone-aware discretionary timestamps.

    ``decision_dates=None`` uses funding dates; an empty tuple never trades.
    Explicit dates must increase and map to distinct next-close executions.
    Funding without a decision remains KRW until the next decision (except
    compulsory tax payments). Mechanical settlement/DRIP instructions persist.
    Whole-share execution requires actual per-share USD market prices, not the
    normalized index levels returned by make_market. Minimum trade size is
    gross security notional, excluding fees; terminal liquidation bypasses it.
    """

    first_month: str
    last_month: str
    monthly_krw: float = 500_000
    rebalance: Rebalance = "sell_rebalance"
    fx_quote_lag_sessions: int = 1
    transaction_cost: float = 0.001
    fx_spread: float = 0.005
    sell_band: float = 0.10
    us_dividend_withholding: float = 0.15
    capital_gains_rate: float = 0.22
    annual_gain_exemption_krw: float = 2_500_000
    korean_dividend_tax: bool = True
    other_comprehensive_krw: float = 0.0
    sellable: tuple[str, ...] | None = None
    decision_dates: tuple[pd.Timestamp, ...] | None = None
    fractional_shares: bool = True
    min_trade_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class NativeDecision:
    """Long-only NAV targets, with missing securities assigned zero.

    Securities + KRW + USD weights must sum to one. ``convert_krw_fraction``
    is exclusively the C2 buy-underweight contract: securities sum to one,
    cash targets are zero, no sales, and only that fraction of *all available*
    KRW (including accumulated deposits) is converted on this decision date.
    Unconverted KRW remains capital, not an unmade contribution.
    """

    security_weights: Mapping[str, float]
    krw_weight: float = 0.0
    usd_weight: float = 0.0
    convert_krw_fraction: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "security_weights", frozen_map(self.security_weights))


@dataclass(frozen=True, slots=True)
class NativeHold:
    """No new discretionary intent; keep prior settlement and DRIP instructions."""


@dataclass(frozen=True, slots=True)
class NativeBuyOnly:
    """One-shot contribution purchase without sales or replacing standing intent.

    ``security_weights`` are anchor NAV weights (sum <= 1). Buy only anchor
    deficits, never beyond ``upper_weights`` at the known decision marks.
    ``max_buy_krw`` limits cash committed including transaction and FX fees,
    valued at known FX. Convert only the KRW needed after using free USD.
    Unused cash remains cash. The policy tracks unused contributions across
    decisions via snapshots, not just the current ``contribution_krw``.
    Price/FX moves after sizing can move realized NAV weights outside the box.
    """

    security_weights: Mapping[str, float]
    max_buy_krw: float
    upper_weights: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "security_weights", frozen_map(self.security_weights))
        object.__setattr__(self, "upper_weights", frozen_map(self.upper_weights))


type NativeAction = NativeDecision | NativeHold | NativeBuyOnly


@dataclass(frozen=True, slots=True)
class NativeObservation:
    """Completed, pre-liquidation close; external flow is the literal KRW deposit.

    Initialize W=H=1 at the first observation. Subsequently multiply W by
    (nav_krw - external_flow_krw) / previous_nav_krw, matching native daily TWR.
    Observation grants no trading permission and contains no future path.
    """

    at_kst: pd.Timestamp
    nav_krw: float
    external_flow_krw: float


@runtime_checkable
class NativeObserver(Protocol):
    """Optional capability on the fresh policy returned by policy_factory."""

    def observe_close(self, observation: NativeObservation, /) -> None: ...


@dataclass(frozen=True, slots=True)
class PendingEvent:
    kind: Literal["purchase", "sale", "dividend"]
    trade_at_kst: pd.Timestamp
    due_at_kst: pd.Timestamp
    ticker: str
    amount_usd: float
    shares: float = 0.0
    basis_finalized_krw: float = 0.0
    basis_provisional_krw: float = 0.0


@dataclass(frozen=True, slots=True)
class NativeSnapshot:
    at_kst: pd.Timestamp
    prior_close_at_kst: pd.Timestamp
    fx_quote_at_kst: pd.Timestamp
    fx_quote_krw_per_usd: float
    fx_known_krw_per_usd: float
    contribution_krw: float
    total_contributed_krw: float
    prices_usd: Mapping[str, float]
    shares: Mapping[str, float]
    basis_finalized_krw: Mapping[str, float]
    basis_provisional_krw: Mapping[str, float]
    receivable_usd: Mapping[str, float]
    security_weights: Mapping[str, float]
    krw_weight: float
    usd_weight: float
    spendable_krw: float
    spendable_usd: float
    tax_reserve_krw: float
    nav_krw: float
    realized_gain_by_year_krw: Mapping[int, float]
    capital_gains_tax_by_year_krw: Mapping[int, float]
    gross_dividends_by_year_krw: Mapping[int, float]
    pending_events: tuple[PendingEvent, ...]
    blocked_usd: float = 0.0


class NativePolicy(Protocol):
    def __call__(self, snapshot: NativeSnapshot, /) -> NativeAction: ...


@dataclass(frozen=True, slots=True)
class DecisionAudit:
    snapshot: NativeSnapshot
    decision: NativeAction


@dataclass(frozen=True, slots=True)
class ExecutionAudit:
    at_kst: pd.Timestamp
    kind: Literal[
        "funding", "krw_to_usd", "usd_to_krw", "buy", "sell",
        "purchase_settlement", "sale_settlement", "dividend", "tax_reserve",
        "split", "buy_restriction", "mandatory_exit",
    ]
    ticker: str = ""
    amount_krw: float = 0.0
    amount_usd: float = 0.0
    shares: float = 0.0
    fee_krw: float = 0.0
    fee_usd: float = 0.0
    basis_krw: float = 0.0
    due_at_kst: pd.Timestamp | None = None
    share_multiplier: float = 1.0
    substitute: str = ""
    mandatory: bool = False


@dataclass(frozen=True, slots=True)
class NativeCashflow:
    at_kst: pd.Timestamp
    amount_krw: float
    kind: Literal["contribution", "liquidation", "late_dividend", "dividend_tax"]
