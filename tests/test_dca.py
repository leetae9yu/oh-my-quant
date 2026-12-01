import pandas as pd
import pytest

from omq.engine.dca import DcaPlan, _xirr_events, run_dca


def test_buys_after_kst_weekend_funding_with_lagged_fx() -> None:
    # Given: February begins on Saturday; a later quote jumps after funding.
    closes = pd.DatetimeIndex(
        ["2020-01-30 06:00", "2020-01-31 06:00", "2020-02-01 06:00",
         "2020-02-04 06:00", "2020-02-05 06:00"], tz="Asia/Seoul"
    )
    returns = pd.Series([0.0] * len(closes), index=closes)
    fx = pd.Series([900.0, 1000.0, 1200.0, 1500.0, 1500.0], index=closes)

    # When: one million won is funded at the first weekday 09:00 KST.
    result = run_dca(returns, fx, DcaPlan("2020-02-01"))

    # Then: conversion uses January 30's eligible quote; purchase is February 4.
    trade = result.ledger.iloc[0]
    assert trade["funding_at_kst"] == pd.Timestamp("2020-02-03 09:00", tz="Asia/Seoul")
    assert trade["fx_reference_at_kst"] == closes[1]
    assert trade["buy_at_kst"] == closes[3]
    assert trade["index_units"] == pytest.approx(1000.0)
    assert result.terminal_krw == pytest.approx(1_500_000.0)


def test_fx_spread_reduces_purchase_and_liquidation_value() -> None:
    # Given: a constant ETF and FX quote with one eligible earlier observation.
    closes = pd.DatetimeIndex(
        ["2020-01-30 06:00", "2020-01-31 06:00", "2020-02-01 06:00",
         "2020-02-04 06:00", "2020-02-05 06:00"], tz="Asia/Seoul"
    )
    returns = pd.Series([0.0] * len(closes), index=closes)
    fx = pd.Series([1000.0] * len(closes), index=closes)

    # When: the same deposit is converted with and without a 10bp spread.
    free = run_dca(returns, fx, DcaPlan("2020-02-01"))
    costly = run_dca(returns, fx, DcaPlan("2020-02-01", fx_spread=0.001))

    # Then: buy and terminal conversion each apply the stated spread once.
    assert free.terminal_krw == pytest.approx(1_000_000.0)
    assert costly.terminal_krw == pytest.approx(1_000_000 / 1.001 * 0.999)


def test_contributions_do_not_count_as_asset_returns() -> None:
    # Given: the ETF and FX are flat across two monthly purchases.
    closes = pd.DatetimeIndex(
        ["2020-01-30 06:00", "2020-01-31 06:00", "2020-02-01 06:00",
         "2020-02-04 06:00", "2020-02-05 06:00", "2020-02-29 06:00",
         "2020-03-03 06:00", "2020-03-04 06:00"], tz="Asia/Seoul"
    )
    returns = pd.Series([0.0] * len(closes), index=closes)
    fx = pd.Series([1000.0] * len(closes), index=closes)

    # When: monthly KRW is deposited into the unchanged asset twice.
    result = run_dca(returns, fx, DcaPlan("2020-02-01"))

    # Then: account value grows from deposits, but TWR risk and XIRR stay zero.
    assert result.paid_krw == 2_000_000
    assert result.terminal_krw == pytest.approx(2_000_000)
    assert result.xirr == pytest.approx(0.0, abs=1e-10)
    assert result.asset_vol_krw == pytest.approx(0.0)
    assert result.asset_mdd_krw == pytest.approx(0.0)


def test_xirr_still_finds_positive_root_with_later_tax_outflow() -> None:
    # Given: a large final sale followed a year later by a small tax payment.
    start = pd.Timestamp("2000-01-01 09:00", tz="Asia/Seoul")
    sale = pd.Timestamp("2026-01-01 09:00", tz="Asia/Seoul")
    tax = pd.Timestamp("2027-01-01 09:00", tz="Asia/Seoul")

    # When: extreme negative trial rates amplify the later tax outflow.
    xirr = _xirr_events(pd.Series([start]), 1.0, [(sale, 1000.0), (tax, -0.1)])

    # Then: use the economically relevant positive root near the deposit.
    assert 0.2 < xirr < 0.4
