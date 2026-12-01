"""Cash entitlements, explicit share changes, and one supported noncash exclusion."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.research.adaptive_market_inputs import AdaptiveMarketInputs, MarketDataError
from omq.research.adaptive_types import ASSETS, Array, AssetBlackout, CashPayout, Mask

TOLERANCE: Final = 5e-6  # Absolute return tolerance for rounded CRSP prices/returns.
XLF_NOTICE: Final = (
    "https://www.sec.gov/Archives/edgar/data/1064641/"
    "000119312516699787/d246445d497.htm"
)


@dataclass(frozen=True, slots=True)
class MarketActions:
    cash: Array
    nonordinary: Array
    multipliers: Array
    payment: dict[tuple[int, int], pd.Timestamp]
    payouts: tuple[CashPayout, ...]
    blackouts: tuple[AssetBlackout, ...]
    split_rows: int
    noncash_mask: Mask


def parse_actions(inputs: AdaptiveMarketInputs, closes: pd.DatetimeIndex) -> MarketActions:
    shape = (len(closes), len(ASSETS))
    cash, nonordinary, multipliers = np.zeros(shape), np.zeros(shape), np.ones(shape)
    payment: dict[tuple[int, int], pd.Timestamp] = {}
    payouts: list[CashPayout] = []
    blackouts: list[AssetBlackout] = []
    split_rows = 0
    noncash_mask = np.zeros(shape, dtype=bool)
    symbols = {permno: ticker for ticker, permno in inputs.symbols.items()}
    actions = inputs.actions
    if actions.select("permno", "disexdt", "disseqnbr").is_duplicated().any():
        raise MarketDataError("Duplicate corporate action identity")
    for row in actions.iter_rows(named=True):
        ticker = symbols[int(row["permno"])]
        ex = kst_closes(pd.DatetimeIndex([row["disexdt"]]))[0]
        t, j = int(closes.get_indexer(pd.DatetimeIndex([ex]))[0]), ASSETS.index(ticker)
        if t < 0:
            raise MarketDataError(f"Action outside exchange calendar: {ticker} {ex}")
        amount = float(row["disdivamt"]) if row["disdivamt"] is not None else 0.0
        if row["dispaymenttype"] == "USD" and amount > 0:
            if row["dispaydt"] is None:
                raise MarketDataError(f"Missing cash payment date: {ticker} {ex}")
            pay = kst_closes(pd.DatetimeIndex([row["dispaydt"]]))[0]
            if pay < ex or ((t, j) in payment and payment[t, j] != pay):
                raise MarketDataError(f"Incompatible cash payment dates: {ticker} {ex}")
            payment[t, j] = pay
            cash[t, j] += amount
            if row["disordinaryflg"] != "Y":
                nonordinary[t, j] += amount
            payouts.append(CashPayout(ticker, ex, pay, amount, str(row["distype"])))
        elif row["distype"] == "FRS" and row["dispaymenttype"] == "SS":
            factor = 1 + float(row["disfacshr"])
            if not np.isfinite(factor) or factor <= 0:
                raise MarketDataError(f"Invalid split factor: {ticker} {ex}")
            multipliers[t, j] *= factor
            split_rows += 1
        elif (
            ticker == "XLF" and str(row["disexdt"]) == "2016-09-19"
            and row["distype"] == "SP" and row["dispaymenttype"] == "OS"
            and int(row["dispermno"]) == 15732 and not blackouts
        ):
            noncash_mask[t, j] = True
            blackouts.append(AssetBlackout(
                ticker, pd.Timestamp("2016-09-07 09:00", tz="Asia/Seoul"),
                pd.Timestamp("2016-09-24 09:00", tz="Asia/Seoul"), ex, XLF_NOTICE,
            ))
        else:
            raise MarketDataError(f"Unsupported corporate action: {ticker} {ex} {row}")
    return MarketActions(
        cash, nonordinary, multipliers, payment, tuple(payouts), tuple(blackouts),
        split_rows, noncash_mask,
    )


def reconcile(
    prices: Array, returns: tuple[Array, Array], actions: MarketActions,
) -> tuple[float, float]:
    """CIZ retx excludes ordinary income, but includes nonordinary CG cash.

    CashPayout amounts use ex-date share units. The ledger accrues BEFORE a
    share change, hence cash * multiplier / previous price is its dividend ratio.
    No action is inferred from a price gap. XLF's excluded noncash residual must
    be accompanied by the forced-exit blackout; holdings must be zero on ex-date.
    """
    total, retx = returns
    previous = np.vstack([np.full(len(ASSETS), np.nan), prices[:-1]])
    implied_total = (prices + actions.cash) * actions.multipliers / previous - 1
    implied_retx = (prices + actions.nonordinary) * actions.multipliers / previous - 1
    valid = np.isfinite(previous) & np.isfinite(prices) & ~actions.noncash_mask
    errors = (np.abs(implied_total - total), np.abs(implied_retx - retx))
    for error in errors:
        if not np.isfinite(error[valid]).all() or (error[valid] > TOLERANCE).any():
            t, j = np.argwhere(valid & (~np.isfinite(error) | (error > TOLERANCE)))[0]
            raise MarketDataError(f"Unreconciled return at row {t}, {ASSETS[j]}: {error[t, j]}")
    return float(np.max(errors[0][valid], initial=0)), float(np.max(errors[1][valid], initial=0))
