import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.data.synthetic_distributions import bond_distributions
from omq.engine.portfolio_dca import PortfolioPlan, make_market, run_portfolio_dca


def test_bond_distributions_follow_historical_rates_and_stop_at_listing() -> None:
    # Given: the 3-month rate doubles in February, while the 20-year rate is stable.
    days = pd.bdate_range("2000-01-03", "2000-04-14")
    closes = kst_closes(days)
    stamps: list[pd.Timestamp] = list(closes)
    rates = pd.DataFrame({
        "date": days,
        "3 Mo": [3.0 if day.month == 1 else 6.0 for day in days],
        "20 Yr": 4.0,
    })

    # When: BIL begins trading in March, but TLT remains synthetic.
    dividends, pay_dates = bond_distributions(
        closes, rates, {"BIL": stamps[list(days).index(pd.Timestamp("2000-03-01"))], "TLT": stamps[-1]}
    )

    # Then: the February BIL payment uses January's 3% accrual; March has no proxy payment.
    feb = stamps[list(days).index(pd.Timestamp("2000-02-01"))]
    mar = stamps[list(days).index(pd.Timestamp("2000-03-01"))]
    bil = dividends["BIL"].to_dict()
    tlt = dividends["TLT"].to_dict()
    assert bil[feb] == pytest.approx(0.03 * 28 / 365)
    assert bil[mar] == 0
    assert tlt[mar] == pytest.approx(0.04 * 29 / 365)
    assert list(pay_dates["BIL"]["ex_date"]) == [pd.Timestamp("2000-02-01")]


def test_synthetic_dividend_changes_tax_without_changing_gross_return() -> None:
    # Given: a flat 4% total-return series with a synthetic February distribution.
    days = pd.bdate_range("1999-12-27", "2000-02-29")
    closes = kst_closes(days)
    rates = pd.DataFrame({"date": days, "3 Mo": 4.0, "20 Yr": 4.0})
    total = pd.DataFrame(0.0, index=closes, columns=["BIL"])
    dividends, pay_dates = bond_distributions(closes, rates, {"BIL": closes[-1]})
    price = total - dividends[["BIL"]]
    fx = pd.Series(1_000.0, index=closes)
    market = make_market(price, total, fx, pay_dates)
    plan = PortfolioPlan(
        {"BIL": 1.0}, "2000-01-01", "2000-02-01", monthly_krw=1_000_000,
        annual_gain_exemption_krw=0, capital_gains_rate=0,
        korean_dividend_tax=False,
    )

    # When: the same cash flow runs with and without withholding.
    taxed = run_portfolio_dca(market, plan)
    untaxed = run_portfolio_dca(market, PortfolioPlan(
        {"BIL": 1.0}, "2000-01-01", "2000-02-01", monthly_krw=1_000_000,
        annual_gain_exemption_krw=0, capital_gains_rate=0,
        korean_dividend_tax=False, us_dividend_withholding=0,
    ))

    # Then: a dividend is taxable, and withholding lowers the terminal value.
    assert taxed.gross_dividends_krw > 0
    assert taxed.us_withheld_krw == pytest.approx(taxed.gross_dividends_krw * 0.15)
    assert untaxed.terminal_krw == pytest.approx(2_000_000)
    assert taxed.terminal_krw < untaxed.terminal_krw


def test_tlt_coupons_do_not_jump_to_the_latest_long_yield() -> None:
    # Given: 20-year yields rise from 2% to 8% in February.
    days = pd.bdate_range("2000-01-03", "2000-03-10")
    closes = kst_closes(days)
    rates = pd.DataFrame({
        "date": days, "20 Yr": [2.0 if day.month == 1 else 8.0 for day in days],
    })

    # When: the March synthetic payout reflects February coupon accrual.
    dividends, _ = bond_distributions(closes, rates, {"TLT": closes[-1]})

    # Then: legacy coupons dilute the new yield, without fixing them at the old yield.
    payout = dividends["TLT"].to_numpy(dtype=float)[days.get_loc("2000-03-01")]
    assert 0.02 * 29 / 365 < payout < 0.08 * 29 / 365
