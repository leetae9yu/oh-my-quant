"""Validated 23-ETF adapter, with causal learning and native share units.

Build: build_adaptive_market(); load: load_adaptive_market().
No model fitting or account replay occurs here. The parent engine MUST enforce
bundle.blackouts and zero XLF holdings at its noncash ex-date. Whole-share
accounts may start only in the actual ETF cohort (2007-06 or later).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_market_actions import TOLERANCE, parse_actions, reconcile
from omq.research.adaptive_market_inputs import (
    OUTPUT, AdaptiveMarketInputs, MarketDataError, align_fx, read_inputs,
)
from omq.research.adaptive_market_io import Json, load_adaptive_market, persist_bundle
from omq.research.adaptive_types import ASSETS, CORE, AdaptiveMarketBundle

__all__ = ["build_adaptive_market", "load_adaptive_market", "AdaptiveMarketInputs"]


def build_adaptive_market(
    *, output_dir: Path | None = OUTPUT, inputs: AdaptiveMarketInputs | None = None,
) -> AdaptiveMarketBundle:
    """Build and validate, optionally persisting NPZ/schema/audit; no pickle.

    Tests may supply explicit source inputs and output_dir=None. The default
    consumes only archived local data. All matrices align to native.closes.
    """
    source = read_inputs() if inputs is None else inputs
    if set(source.symbols) != set(ASSETS) or len(set(source.symbols.values())) != len(ASSETS):
        raise MarketDataError("Expected exactly 23 unique registered ETF identities")
    daily = source.daily.sort("date")
    if daily.select("permno", "date").is_duplicated().any():
        raise MarketDataError("Duplicate daily security/date")
    if set(daily["permno"].unique()) != set(source.symbols.values()):
        raise MarketDataError("Daily securities differ from registered identities")
    observed = kst_closes(pd.DatetimeIndex(daily["date"].unique().to_list()))
    closes = source.learning.returns.index.union(observed).sort_values()
    closes = pd.DatetimeIndex(closes[closes <= observed.max()])
    fx_index, fx_values, native_fx, learning_fx = align_fx(source.fx, closes)
    # Preserve every warmup session after FX begins, not a 2000 account slice.
    available = np.flatnonzero(np.isfinite(learning_fx) & np.isfinite(native_fx))
    if not len(available):
        raise MarketDataError("No causally available FX")
    start = int(available[0])
    if observed.min() < closes[start]:
        raise MarketDataError("FX starts after actual ETF observations")
    closes, native_fx, learning_fx = closes[start:], native_fx[start:], learning_fx[start:]
    shape = (len(closes), len(ASSETS))
    prices, total, retx = (np.full(shape, np.nan) for _ in range(3))
    actual = np.zeros(shape, dtype=bool)
    learning = np.full(shape, np.nan)
    proxy = np.zeros(shape, dtype=bool)
    coverage: list[Json] = []
    for j, ticker in enumerate(ASSETS):
        table = daily.filter(pl.col("permno") == source.symbols[ticker])
        times = kst_closes(pd.DatetimeIndex(table["date"].to_list()))
        positions = closes.get_indexer(times)
        if (positions < 0).any() or not np.array_equal(
            positions, np.arange(positions[0], len(closes)),
        ):
            raise MarketDataError(f"Missing listed exchange session: {ticker}")
        p, r, x = (table[name].to_numpy() for name in ("prc", "ret", "retx"))
        if not np.isfinite(p).all() or (p <= 0).any():
            raise MarketDataError(f"Invalid actual price: {ticker}")
        if (
            not np.isnan(r[0]) or not np.isnan(x[0])
            or not np.isfinite(r[1:]).all() or not np.isfinite(x[1:]).all()
            or (r[1:] <= -1).any() or (x[1:] <= -1).any()
        ):
            raise MarketDataError(f"Invalid observed returns or first-IPO return: {ticker}")
        prices[positions, j], total[positions, j], retx[positions, j] = p, r, x
        actual[positions, j] = True
        if ticker in CORE:
            core = source.learning.returns[ticker].reindex(closes).to_numpy(dtype=float)
            before = np.arange(len(closes)) <= positions[0]
            learning[before, j] = core[before]
            proxy[before, j] = np.isfinite(core[before])
        # The raw IPO return stays undefined. Only the already registered core
        # proxy may bridge that learning point; never fabricate a zero or QLD.
        first_observed = 1 if ticker in CORE else 0
        learning[positions[first_observed:], j] = r[first_observed:]
        coverage.append({"ticker": ticker, "first_actual_kst": str(times[0]), "rows": len(p)})

    actions = parse_actions(source, closes)
    for t, j in actions.payment:
        if t == 0 or not actual[t, j] or not actual[t - 1, j]:
            raise MarketDataError(f"Cash action lacks adjacent actual prices: {ASSETS[j]}")
    if ((actions.multipliers != 1) & ~actual).any():
        raise MarketDataError("Split outside actual history")
    excluded: list[Json] = []
    checked_total, checked_retx = total.copy(), retx.copy()
    for blackout in actions.blackouts:
        t = int(closes.get_indexer(pd.DatetimeIndex([blackout.ex_at_kst]))[0])
        j = ASSETS.index(blackout.ticker)
        if t <= 0 or not actual[t - 1:t + 1, j].all():
            raise MarketDataError("Noncash action lacks actual ex-date prices")
        excluded.append({
            "ticker": blackout.ticker, "ex_at_kst": str(blackout.ex_at_kst),
            "price_return_minus_total": float(prices[t, j] / prices[t - 1, j] - 1 - total[t, j]),
            "required_exdate_holdings": 0, "invented_cash_usd": 0,
        })
        checked_total[t, j] = checked_retx[t, j] = np.nan
    residual_total, residual_retx = reconcile(prices, (checked_total, checked_retx), actions)
    multipliers = actions.multipliers.copy()
    previous = np.vstack([np.full(len(ASSETS), np.nan), prices[:-1]])
    dividends = np.divide(
        actions.cash * multipliers, previous,
        out=np.zeros(shape), where=actions.cash > 0,
    )
    payment = dict(actions.payment)
    conversions: list[Json] = []
    estimated = source.estimated
    old_positions = estimated.closes.get_indexer(closes)
    for ticker in ("GLD", "BIL"):
        j, old_j = ASSETS.index(ticker), estimated.tickers.index(ticker)
        first = int(np.flatnonzero(actual[:, j])[0])
        virtual = (np.arange(len(closes)) < first) & (old_positions >= 0)
        prices[virtual, j] = estimated.price[old_positions[virtual], old_j]
        dividends[virtual, j] = estimated.dividend[old_positions[virtual], old_j]
        for t in map(int, np.flatnonzero(virtual & (dividends[:, j] > 0))):
            payment[t, j] = estimated.payment[int(old_positions[t]), old_j]
        # Convert units only when the first actual quote is known. Preserve the
        # old estimated path's transition-close NAV, NOT a future-scaled past.
        if first > 0 and np.isfinite(prices[first - 1, j]):
            old_t = int(old_positions[first])
            if old_t < 0 or actions.cash[first, j] or multipliers[first, j] != 1:
                raise MarketDataError(f"Unsupported proxy transition: {ticker}")
            virtual_close = float(estimated.price[old_t, old_j])
            if not np.isfinite(virtual_close) or virtual_close <= 0:
                raise MarketDataError(f"Missing transition proxy price: {ticker}")
            multipliers[first, j] = virtual_close / prices[first, j]
            dividends[first, j] = estimated.dividend[old_t, old_j]
            if dividends[first, j] > 0:
                payment[first, j] = estimated.payment[old_t, old_j]
            conversions.append({
                "ticker": ticker, "at_kst": str(closes[first]),
                "virtual_close_usd": virtual_close,
                "actual_close_usd": float(prices[first, j]),
                "share_multiplier": float(multipliers[first, j]),
                "basis_change": 0,
            })
    ratio = np.full(len(closes), np.nan)
    ratio[1:] = learning_fx[1:] / learning_fx[:-1]
    krw = (1 + learning) * ratio[:, None] - 1
    native = PortfolioMarket(
        closes, ASSETS, prices, dividends, payment, fx_index, fx_values, native_fx,
    )
    bundle = AdaptiveMarketBundle(
        native, multipliers, learning, krw, actual, proxy, actions.payouts, actions.blackouts,
    )
    audit: dict[str, Json] = {
        "built_at_kst": str(pd.Timestamp.now(tz="Asia/Seoul")),
        "daily_rows": daily.height, "actions": source.actions.height,
        "cash_rows": len(actions.payouts), "split_rows": actions.split_rows,
        "cash_rows_by_type": {
            kind: sum(p.source_type == kind for p in actions.payouts)
            for kind in sorted({p.source_type for p in actions.payouts})
        },
        "sessions": len(closes), "first_close_kst": str(closes[0]),
        "last_close_kst": str(closes[-1]), "coverage": coverage,
        "reconciliation_absolute_tolerance": TOLERANCE,
        "max_total_return_residual": residual_total,
        "max_retx_residual": residual_retx,
        "supported_noncash_exceptions": excluded,
        "proxy_unit_conversions": conversions,
        "learning_fx_missing_sessions": int(np.isnan(learning_fx).sum()),
        "learning_fx_rule": "raw H2 AR cross; strictly prior US date; maximum age 7 calendar days",
        "native_fx_rule": "raw H2 AR cross; source-day KST close; last quote at/before event",
        "income_rule": "USD cash includes CG/ROC; standardized distribution tax assumption",
        "retx_rule": "CIZ retx includes nonordinary cash; do not infer splits from it",
        "conversion_rule": "First actual close converts existing virtual units; prior values untouched",
        "cohort_rule": "Execution >=2000; whole shares only actual cohort >=2007-06",
        "blackout_rule": "Parent must force exit after known date; XLF ex-date holdings must equal zero",
        "strategy_fits_or_backtests": False,
    }
    if output_dir is not None:
        persist_bundle(bundle, audit, output_dir)
    return bundle
