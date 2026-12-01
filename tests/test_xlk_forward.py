"""Audited XLK boundary and the no-unobserved-FX gate."""

import pandas as pd
import pytest

from omq.data.nasdaq_tail import ETFTail
from omq.data.xlk_forward import audit_xlk, require_observed_fx


def _overlap() -> tuple[ETFTail, ETFTail, pd.DataFrame, pd.DataFrame]:
    days = pd.to_datetime(["2025-12-01", "2025-12-22", "2025-12-31", "2026-01-02"])
    public = ETFTail(
        pd.DataFrame({
            "ticker": ["XLK"] * 4, "date": days,
            "close": [98.0, 99.0, 100.0, 97.0],
        }),
        pd.DataFrame([(
            "XLK", days[1], pd.Timestamp("2025-12-24"), 0.25,
        ), (
            "XLK", days[3], pd.Timestamp("2026-02-02"), 3.0,
        )], columns=["ticker", "ex_date", "pay_date", "amount"]),
    )
    peers = ETFTail(
        pd.DataFrame([
            ("SPY", day, 100.0) for day in days
        ], columns=["ticker", "date", "close"]),
        pd.DataFrame(columns=["ticker", "ex_date", "pay_date", "amount"]),
    )
    daily = pd.DataFrame({
        "date": days[:3], "prc": [196.0, 99.0, 100.0],
        "div": [0.0, 0.25, 0.0],
    })
    payouts = pd.DataFrame({
        "ex_date": [days[1]], "amount": [0.25],
    })
    return public, peers, daily, payouts


def test_first_forward_close_uses_crsp_boundary_and_cash_once() -> None:
    # Given: a 100-dollar CRSP boundary and a 97-dollar ex-date close.
    public, peers, daily, payouts = _overlap()
    # When: the overlapping public closes and dated issuer cash are audited.
    result = audit_xlk(public, peers, daily, payouts, pd.Timestamp("2025-12-31"))
    # Then: raw price loses 3%, ex-date total is flat, payment remains February.
    assert result.price.iloc[0] == pytest.approx(-0.03)
    assert result.total.iloc[0] == pytest.approx(0.0)
    assert result.payments["pay_date"].iloc[0] == pd.Timestamp("2026-02-02")


def test_missing_common_session_cannot_make_a_forward_return() -> None:
    # Given: all peer ETFs report the boundary but XLK lacks that close.
    public, peers, daily, payouts = _overlap()
    public.prices.drop(index=2, inplace=True)
    # When/Then: there is no defensible first-forward denominator.
    with pytest.raises(ValueError, match="continuous and common"):
        _ = audit_xlk(public, peers, daily, payouts, pd.Timestamp("2025-12-31"))


def test_shared_missing_us_session_is_not_silent() -> None:
    # Given: both vendors omit January 2, so cross-vendor equality still holds.
    public, peers, daily, payouts = _overlap()
    public.prices.loc[3, "date"] = pd.Timestamp("2026-01-05")
    peers.prices.loc[3, "date"] = pd.Timestamp("2026-01-05")
    public.distributions.loc[1, "ex_date"] = pd.Timestamp("2026-01-05")
    # When/Then: an independent US session calendar detects the common omission.
    with pytest.raises(ValueError, match="Missing or extra"):
        _ = audit_xlk(public, peers, daily, payouts, pd.Timestamp("2025-12-31"))


def test_crsp_cash_and_raw_close_disagreement_are_rejected() -> None:
    # Given: a vendor close disagrees with CRSP on the prior day.
    public, peers, daily, payouts = _overlap()
    public.prices.loc[2, "close"] = 101.0
    # When/Then: overlap failure precedes return construction.
    with pytest.raises(ValueError, match="split-normalized closes disagree"):
        _ = audit_xlk(public, peers, daily, payouts, pd.Timestamp("2025-12-31"))


def test_payment_and_settlement_require_observed_fx_quotes() -> None:
    # Given: a payable date after the last observed FX date.
    quotes = pd.DatetimeIndex(["2026-09-02", "2026-09-25"])
    due = pd.Series(pd.to_datetime(["2026-10-30"]))
    # When/Then: September's SPY receivable cannot be converted in September.
    with pytest.raises(ValueError, match="2026-10-30"):
        require_observed_fx(quotes, due, pd.Timestamp("2026-09-02"))
    require_observed_fx(
        pd.DatetimeIndex(quotes.append(pd.DatetimeIndex(["2026-10-30"]))),
        due, pd.Timestamp("2026-09-02"),
    )
