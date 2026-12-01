"""The forward splice preserves raw price moves and dated cash separately."""

from dataclasses import replace

import pandas as pd
import pytest

from omq.data.nasdaq_tail import ETFTail, TICKERS
from omq.data.forward_market import observed_forward_fx, require_complete_fx, tail_returns
from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import (
    PortfolioPlan, make_market, run_portfolio_dca, strict_spy_qqq_gates,
)


def test_raw_close_ex_date_and_later_payment_are_counted_once() -> None:
    # Given: every ETF has a previous close and SPY falls by exactly its payout.
    dates = pd.to_datetime(["2025-12-31", "2026-01-02"])
    prices = pd.DataFrame(
        [(ticker, day, 98.0 if ticker == "SPY" and day == dates[1] else 100.0)
         for ticker in TICKERS for day in dates],
        columns=["ticker", "date", "close"],
    )
    payout = pd.DataFrame([
        ("SPY", dates[1], pd.Timestamp("2026-02-02"), 2.0),
    ], columns=["ticker", "ex_date", "pay_date", "amount"])

    # When: raw closes are spliced into CRSP-style return and payment inputs.
    price, total, payments = tail_returns(
        ETFTail(prices, payout), pd.Timestamp("2025-12-31")
    )
    historical = pd.DataFrame(
        0.0, index=kst_closes(pd.DatetimeIndex([dates[0]])), columns=list(TICKERS)
    )
    fx = pd.Series(1_000.0, index=historical.index.append(price.index))
    market = make_market(
        pd.concat([historical, price]),
        pd.concat([historical, total]), fx, payments,
    )

    # Then: ex-date total return is flat and the 2% cash pays in February.
    assert price.to_numpy(dtype=float)[0, 0] == pytest.approx(-0.02)
    assert total.to_numpy(dtype=float)[0, 0] == pytest.approx(0.0)
    assert market.dividend[1, 0] == pytest.approx(0.02)
    assert market.payment[(1, 0)] == kst_closes(
        pd.DatetimeIndex(["2026-02-02"])
    )[0]


def test_forward_cohort_waits_for_distribution_payment_fx() -> None:
    # Given: September's SPY ex-date is known, but cash is payable October 30.
    tail = ETFTail(
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-30"), 100.0,
        )], columns=["ticker", "date", "close"]),
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-18"), pd.Timestamp("2026-10-30"), 1.9,
        )], columns=["ticker", "ex_date", "pay_date", "amount"]),
    )

    # When/Then: a mid-October FX file cannot price the unpaid receivable.
    with pytest.raises(ValueError, match="2026-10-15"):
        require_complete_fx(
            tail, pd.Timestamp("2026-09-01"),
            pd.bdate_range("2026-09-01", "2026-10-15"),
        )
    require_complete_fx(
        tail, pd.Timestamp("2026-09-01"),
        pd.bdate_range("2026-09-01", "2026-11-02"),
    )


def test_forward_uses_observed_payment_fx_beyond_unchanged_cached_history() -> None:
    # Given: September's cached history ends before the October 30 cash payment.
    cache = pd.Series(
        1_000.0, index=kst_closes(pd.DatetimeIndex(["2026-09-23"]))
    )
    recent = pd.DataFrame([
        (day, ticker, "AR", value)
        for day, krw in (
            ("2026-09-23", 1_000.0),
            ("2026-10-01", 1_200.0),
            ("2026-10-30", 1_430.0),
        )
        for ticker, value in (("USD", 1.0), ("KRW", krw))
    ], columns=["date", "tocurd", "exrattpd", "exratd"])
    tail = ETFTail(
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-30"), 100.0,
        )], columns=["ticker", "date", "close"]),
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-18"), pd.Timestamp("2026-10-30"), 1.9,
        )], columns=["ticker", "ex_date", "pay_date", "amount"]),
    )

    # When: newly observed WRDS rates are joined in memory, without modifying cache.
    merged = observed_forward_fx(cache, recent)

    # Then: the original cache remains stale, but the exact payment FX is usable.
    assert cache.index.max() == kst_closes(pd.DatetimeIndex(["2026-09-23"]))[0]
    assert merged.loc[kst_closes(pd.DatetimeIndex(["2026-10-30"]))[0]] == 1_430.0
    require_complete_fx(
        tail, pd.Timestamp("2026-09-01"),
        pd.DatetimeIndex(merged.index).tz_convert("America/New_York")
        .tz_localize(None).normalize(),
    )


def test_forward_cohort_rejects_payment_fx_gap_despite_later_quotes() -> None:
    # Given: the October 30 dividend FX is absent, but November 2 is present.
    tail = ETFTail(
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-30"), 100.0,
        )], columns=["ticker", "date", "close"]),
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-18"), pd.Timestamp("2026-10-30"), 1.9,
        )], columns=["ticker", "ex_date", "pay_date", "amount"]),
    )
    fx_dates = pd.bdate_range("2026-09-01", "2026-11-02").difference(
        pd.DatetimeIndex(["2026-10-30"])
    )

    # When/Then: a later FX quote must not mask the missing payout-day quote.
    with pytest.raises(ValueError, match="2026-10-30"):
        require_complete_fx(tail, pd.Timestamp("2026-09-01"), fx_dates)


def test_forward_cohort_rejects_missing_settlement_fx_amid_later_quotes() -> None:
    # Given: the September sale settles October 1, but only that FX is absent.
    tail = ETFTail(
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-30"), 100.0,
        )], columns=["ticker", "date", "close"]),
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-09-18"), pd.Timestamp("2026-10-30"), 1.9,
        )], columns=["ticker", "ex_date", "pay_date", "amount"]),
    )
    fx_dates = pd.bdate_range("2026-09-01", "2026-11-02").difference(
        pd.DatetimeIndex(["2026-10-01"])
    )

    # When/Then: a later payment-day FX does not fill the sale-settlement gap.
    with pytest.raises(ValueError, match="2026-10-01"):
        require_complete_fx(tail, pd.Timestamp("2026-09-01"), fx_dates)


def test_forward_settlement_uses_bank_calendar_across_new_year() -> None:
    # Given: the last 2026 US close is December 31; January 1 is a bank holiday.
    tail = ETFTail(
        pd.DataFrame([(
            "SPY", pd.Timestamp("2026-12-31"), 100.0,
        )], columns=["ticker", "date", "close"]),
        pd.DataFrame(columns=["ticker", "ex_date", "pay_date", "amount"]),
    )
    fx_dates = pd.bdate_range("2026-12-01", "2027-01-04").difference(
        pd.DatetimeIndex(["2027-01-01"])
    )

    # When/Then: the observed January 4 settlement quote is sufficient.
    require_complete_fx(tail, pd.Timestamp("2026-12-01"), fx_dates)


@pytest.mark.parametrize(
    ("xirr", "vol", "mdd", "cvar95", "expected"),
    [
        (0.16, 0.19, -0.39, -0.029, (True, True, True, True)),
        (0.15, 0.20, -0.40, -0.030, (False, False, False, False)),
        (0.16, 0.19, -0.41, -0.031, (True, True, False, False)),
    ],
)
def test_forward_strict_gates_reject_ties_and_worse_negative_tails(
    xirr: float, vol: float, mdd: float, cvar95: float,
    expected: tuple[bool, bool, bool, bool],
) -> None:
    # Given: real typed portfolio results, with only the four scored metrics set.
    closes = kst_closes(pd.DatetimeIndex([
        "2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03",
        "2025-02-03", "2025-02-04",
    ]))
    returns = pd.DataFrame(0.0, index=closes, columns=["SPY", "QQQ"])
    fx_index = closes.append(kst_closes(pd.DatetimeIndex(["2025-02-05"])))
    market = make_market(returns, returns, pd.Series(1000.0, index=fx_index), {})
    base = run_portfolio_dca(
        market, PortfolioPlan({"SPY": 1.0}, "2025-01-01", "2025-02-01")
    )
    spy = replace(base, xirr=0.12, vol=0.20, mdd=-0.40, cvar95=-0.030)
    qqq = replace(base, xirr=0.15)
    candidate = replace(base, xirr=xirr, vol=vol, mdd=mdd, cvar95=cvar95)

    # When: the locked forward scorecard compares candidate to matched controls.
    gates = strict_spy_qqq_gates(candidate, spy, qqq)

    # Then: only strict return and lower-risk values pass, including negative tails.
    assert gates == expected
