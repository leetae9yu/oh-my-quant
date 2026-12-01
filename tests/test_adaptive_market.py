"""Synthetic source fixtures exercise the adapter, not strategy backtests."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from omq.data.panel import kst_closes
from omq.engine.native_accounting import Dividend, NativeBook
from omq.engine.native_corporate_actions import apply_share_changes
from omq.engine.native_decisions import NativePlan
from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_market import build_adaptive_market, load_adaptive_market
from omq.research.adaptive_market_inputs import AdaptiveMarketInputs, MarketDataError, align_fx, utc_ns
from omq.research.adaptive_types import ASSETS
from omq.research.conditional_inputs import LearningDaily


@pytest.fixture
def inputs() -> AdaptiveMarketInputs:
    days = pd.bdate_range("2016-09-01", "2016-09-30")
    closes = kst_closes(days)
    symbols = {ticker: j + 1 for j, ticker in enumerate(ASSETS)}
    rows = []
    for ticker, permno in symbols.items():
        first = {"GLD": 5, "BIL": 7, "QLD": 4, "EFA": 8}.get(ticker, 1)
        for t in range(first, len(days)):
            price = 100.0
            # USD CG + ordinary cash on Sep19, then a two-for-one split.
            if ticker == "QLD" and t >= 12:
                price = 94.0 if t == 12 else 47.0
            if ticker == "XLF" and t >= 12:
                price = 81.0
            rows.append({
                "permno": permno, "date": days[t].date(), "prc": price,
                "ret": np.nan if t == first else 0.0,
                "retx": np.nan if t == first else (-0.01 if ticker == "QLD" and t == 12 else 0.0),
            })
    actions = pl.DataFrame({
        "permno": [symbols["QLD"]] * 3 + [symbols["XLF"]],
        "disexdt": [days[t].date() for t in [12, 12, 13, 12]],
        "disseqnbr": [1, 2, 1, 1],
        "disordinaryflg": ["Y", "N", "N", "N"],
        "distype": ["CD", "CG", "FRS", "SP"],
        "dispaymenttype": ["USD", "USD", "SS", "OS"],
        "disdivamt": [1.0, 5.0, None, 19.0],
        "disfacshr": [0.0, 0.0, 1.0, 0.0],
        "dispaydt": [days[t].date() for t in [15, 15, 13, 15]],
        "dispermno": [None, None, None, 15732],
    })
    learning = pd.DataFrame(0.01, index=closes, columns=list(ASSETS))
    # Deliberately extreme hypothetical QLD: the adapter must never use it.
    learning["QLD"] = 8.0
    virtual_price = np.full((len(days), len(ASSETS)), 2.0)
    virtual_dividend = np.zeros_like(virtual_price)
    virtual_dividend[3, ASSETS.index("BIL")] = 0.01
    estimated = PortfolioMarket(
        closes, ASSETS, virtual_price, virtual_dividend,
        {(3, ASSETS.index("BIL")): closes[6]},
        utc_ns(closes), np.full(len(days), 1000.0), np.full(len(days), 1000.0),
    )
    fx_days = pd.bdate_range("2016-08-31", "2016-09-30")
    fx = pl.DataFrame({
        "date": [day.to_pydatetime() for day in fx_days for _ in range(2)],
        "tocurd": ["KRW", "USD"] * len(fx_days), "exrattpd": ["AR"] * (len(fx_days) * 2),
        "exratd": [1000.0, 1.0] * len(fx_days),
    })
    return AdaptiveMarketInputs(
        pl.DataFrame(rows), actions, symbols,
        LearningDaily(learning, pd.DataFrame("proxy", index=closes, columns=list(ASSETS))),
        estimated, fx,
    )


def test_staggered_listing_keeps_calendar_and_first_return_missing(inputs: AdaptiveMarketInputs) -> None:
    # Given / When
    bundle = build_adaptive_market(inputs=inputs, output_dir=None)
    # Then: no intersection, no false IPO return, no synthetic QLD execution/learning.
    assert bundle.native.closes.equals(inputs.learning.returns.index)
    for ticker, first in [("QLD", 4), ("EFA", 8)]:
        j = ASSETS.index(ticker)
        assert np.isnan(bundle.learning_usd[first, j])
        assert not bundle.proxy_learning[first, j]
        assert bundle.actual_mask[first, j]
    qld = ASSETS.index("QLD")
    assert np.isnan(bundle.learning_usd[:5, qld]).all()
    assert np.isnan(bundle.native.price[:4, qld]).all()
    assert bundle.learning_usd[5, qld] == 0


def test_declared_core_proxy_survives_an_unobserved_ipo_return(inputs: AdaptiveMarketInputs) -> None:
    # Given: the registered underlying proxy has an observed1% return on IPO day,
    # while the actual ETF's first return is undefined, not an observed zero.
    # When
    bundle = build_adaptive_market(inputs=inputs, output_dir=None)
    # Then: preserve the known learning source and explicitly label it a proxy.
    for ticker, first in (("GLD", 5), ("BIL", 7)):
        j = ASSETS.index(ticker)
        assert bundle.learning_usd[first, j] == pytest.approx(0.01)
        assert bundle.proxy_learning[first, j]
        assert bundle.actual_mask[first, j]


def test_future_ipo_prices_cannot_change_past_values(inputs: AdaptiveMarketInputs) -> None:
    # Given: only GLD's future actual share-price unit changes.
    original = build_adaptive_market(inputs=inputs, output_dir=None)
    changed = replace(inputs, daily=inputs.daily.with_columns(
        pl.when(pl.col("permno") == inputs.symbols["GLD"])
        .then(pl.col("prc") * 7).otherwise(pl.col("prc")).alias("prc"),
    ))
    # When
    perturbed = build_adaptive_market(inputs=changed, output_dir=None)
    # Then: no future quote rescales old virtual prices, payouts, or learning.
    for left, right in [
        (original.native.price, perturbed.native.price),
        (original.native.dividend, perturbed.native.dividend),
        (original.share_multipliers, perturbed.share_multipliers),
        (original.learning_usd, perturbed.learning_usd),
        (original.learning_krw, perturbed.learning_krw),
    ]:
        np.testing.assert_equal(left[:5], right[:5])
    j = ASSETS.index("GLD")
    assert perturbed.share_multipliers[5, j] * perturbed.native.price[5, j] == pytest.approx(2)


def test_cg_cash_is_not_a_split_or_double_counted_income(inputs: AdaptiveMarketInputs) -> None:
    # Given
    bundle = build_adaptive_market(inputs=inputs, output_dir=None)
    j, t = ASSETS.index("QLD"), 12
    book = NativeBook.empty(len(ASSETS))
    book.shares[j], book.basis[j] = 2.0, 200_000.0
    gross = book.shares[j] * bundle.native.price[t - 1, j] * bundle.native.dividend[t, j]
    book.receivable[j] = gross
    book.dividends.append(Dividend(j, bundle.native.closes[t], bundle.native.closes[15], gross, gross))
    # When: an ex-date entitlement, a later split, then payment through the real book.
    ex_nav = book.nav(bundle.native.price[t], 1000)
    apply_share_changes(book, bundle.share_multipliers[13], bundle.native, NativePlan("2016-09", "2016-09"), 13)
    book.advance(bundle.native, NativePlan("2016-09", "2016-09"), bundle.native.closes[15])
    # Then: price+cash return is zero; CG is paid once and never changes share units.
    assert gross == pytest.approx(12)
    assert bundle.share_multipliers[t, j] == 1
    assert ex_nav == pytest.approx(200_000)
    assert book.nav(bundle.native.price[15], 1000) == pytest.approx(200_000)
    assert book.shares[j] == 4
    assert book.basis[j] == 200_000
    assert book.usd == 12
    assert book.receivable[j] == 0
    assert [p.amount_usd for p in bundle.payouts] == [1, 5]


def test_noncash_action_emits_exact_blackout_without_fake_cash(inputs: AdaptiveMarketInputs) -> None:
    # Given / When
    bundle = build_adaptive_market(inputs=inputs, output_dir=None)
    # Then
    blackout, = bundle.blackouts
    assert blackout.known_at_kst == pd.Timestamp("2016-09-07 09:00", tz="Asia/Seoul")
    assert blackout.blocked_until_kst == pd.Timestamp("2016-09-24 09:00", tz="Asia/Seoul")
    assert blackout.ex_at_kst == bundle.native.closes[12]
    j = ASSETS.index("XLF")
    assert bundle.native.dividend[12, j] == 0
    assert bundle.share_multipliers[12, j] == 1
    assert all(p.ticker != "XLF" for p in bundle.payouts)
    assert bundle.learning_usd[12, j] == 0


def test_same_ex_cash_requires_identical_payment_dates(inputs: AdaptiveMarketInputs) -> None:
    # Given: same ex-date CG and ordinary cash have different payment dates.
    changed = replace(inputs, actions=inputs.actions.with_columns(
        pl.when(pl.col("distype") == "CG").then(pl.col("dispaydt") + pl.duration(days=1))
        .otherwise(pl.col("dispaydt")).alias("dispaydt"),
    ))
    # When / Then
    with pytest.raises(MarketDataError, match="payment dates"):
        build_adaptive_market(inputs=changed, output_dir=None)


@pytest.mark.parametrize("defect", ["missing_price", "unexplained_gap", "missing_cg", "first_return"])
def test_source_defects_fail_instead_of_becoming_proxies(inputs: AdaptiveMarketInputs, defect: str) -> None:
    # Given
    daily, actions = inputs.daily, inputs.actions
    spy = pl.col("permno") == inputs.symbols["SPY"]
    if defect == "missing_price":
        daily = daily.filter(~(spy & (pl.col("date") == pl.date(2016, 9, 9))))
    elif defect == "unexplained_gap":
        daily = daily.with_columns(pl.when(spy & (pl.col("date") >= pl.date(2016, 9, 9)))
                                  .then(pl.col("prc") * 0.5).otherwise(pl.col("prc")).alias("prc"))
    elif defect == "missing_cg":
        actions = actions.filter(pl.col("distype") != "CG")
    else:
        daily = daily.with_columns(pl.col("ret").fill_nan(0.0))
    # When / Then
    with pytest.raises(MarketDataError):
        build_adaptive_market(inputs=replace(inputs, daily=daily, actions=actions), output_dir=None)


def test_fx_uses_strict_prior_date_and_rejects_stale_learning_quote(inputs: AdaptiveMarketInputs) -> None:
    # Given: one old quote followed by a quote on a target US date.
    raw = inputs.fx.filter(pl.col("date").is_in([
        pd.Timestamp("2016-08-31"), pd.Timestamp("2016-09-09"),
    ])).with_columns(
        pl.when((pl.col("date") == pd.Timestamp("2016-09-09")) & (pl.col("tocurd") == "KRW"))
        .then(2000.0).otherwise(pl.col("exratd")).alias("exratd"),
    )
    # When
    _, _, native, learning = align_fx(raw, kst_closes(pd.DatetimeIndex(["2016-09-07", "2016-09-08", "2016-09-09", "2016-09-12"])))
    # Then: seven days is allowed, eight is not; same-day FX is native only.
    np.testing.assert_equal(learning, [1000, np.nan, np.nan, 2000])
    np.testing.assert_equal(native, [1000, 1000, 2000, 2000])


def test_pickle_free_round_trip_retains_cash_and_blackout(inputs: AdaptiveMarketInputs, tmp_path: Path) -> None:
    # Given
    original = build_adaptive_market(inputs=inputs, output_dir=tmp_path)
    # When
    loaded = load_adaptive_market(tmp_path)
    # Then
    for name in ("share_multipliers", "learning_usd", "learning_krw", "actual_mask", "proxy_learning"):
        np.testing.assert_equal(getattr(loaded, name), getattr(original, name))
    for name in ("price", "dividend", "fx_index", "fx_values", "fx_close"):
        np.testing.assert_equal(getattr(loaded.native, name), getattr(original.native, name))
    assert loaded.native.payment == original.native.payment
    assert loaded.payouts == original.payouts
    assert loaded.blackouts == original.blackouts
    with np.load(tmp_path / "market.npz", allow_pickle=False) as saved:
        assert all(saved[name].dtype.kind != "O" for name in saved.files)
