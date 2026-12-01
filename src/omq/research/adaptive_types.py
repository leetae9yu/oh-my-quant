"""Shared immutable market contracts for the registered adaptive-model program."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.engine.portfolio_dca import PortfolioMarket

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
ASSETS: Final = (
    "SPY", "QQQ", "GLD", "BIL", "TLT", "IEF", "IWM", "EFA",
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
    "QLD", "EEM", "TIP", "LQD", "HYG", "IAU",
)
CORE: Final = ("SPY", "QQQ", "GLD", "BIL")
GLOBAL: Final = ("SPY", "QQQ", "IWM", "EFA", "EEM", "GLD", "IEF", "TLT", "TIP", "LQD", "HYG")
SECTORS: Final = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
BONDS: Final = ("BIL", "IEF", "TLT", "TIP", "LQD", "HYG")
GROWTH: Final = ("QQQ", "GLD", "BIL")
LEVERAGED: Final = ("QQQ", "QLD", "GLD", "IEF", "BIL")


@dataclass(frozen=True, slots=True)
class CashPayout:
    """Observed payout amount in the share unit applicable on its ex-date."""

    ticker: str
    ex_at_kst: pd.Timestamp
    pay_at_kst: pd.Timestamp
    amount_usd: float
    source_type: str


@dataclass(frozen=True, slots=True)
class AssetBlackout:
    """Publicly known forced-exit decision and temporary new-buy exclusion."""

    ticker: str
    known_at_kst: pd.Timestamp
    blocked_until_kst: pd.Timestamp
    ex_at_kst: pd.Timestamp
    source: str


@dataclass(frozen=True, slots=True)
class AdaptiveMarketBundle:
    """All matrices follow native.closes and ASSETS without calendar compression.

    native.price uses actual share prices when listed and declared GLD/BIL
    virtual units before listing. share_multipliers includes disclosed proxy
    conversion units at first actual close. No account executes before2000.
    Learning core proxies may precede ETF listing; QLD/new funds never do.
    """

    native: PortfolioMarket
    share_multipliers: Array
    learning_usd: Array
    learning_krw: Array
    actual_mask: Mask
    proxy_learning: Mask
    payouts: tuple[CashPayout, ...]
    blackouts: tuple[AssetBlackout, ...]


@dataclass(frozen=True, slots=True)
class ModelFitAudit:
    model: str
    fit_at_kst: pd.Timestamp
    first_origin_kst: pd.Timestamp
    latest_label_kst: pd.Timestamp
    origins: int
    rows: int
    detail: str = ""


@dataclass(frozen=True, slots=True)
class PreparedSignals:
    """Market-only output; uncomputed rows must never become warm-up trades.

    weights is [close, ASSETS plus native KRW cash]. Unready rows are NaN;
    the account adapter applies C-F using the matching readiness control.
    forecasts contains named numeric arrays aligned on the same close axis.
    """

    name: str
    weights: Array
    computed: Mask
    ready: Mask
    forecasts: Mapping[str, Array]
    fit_audits: tuple[ModelFitAudit, ...] = ()
