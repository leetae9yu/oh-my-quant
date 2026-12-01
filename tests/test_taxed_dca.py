import pandas as pd
import pytest

from omq.engine.dca import DcaPlan
from omq.engine.taxed_dca import (
    TaxDcaPlan,
    TaxMarketData,
    _settlement_sessions,
    run_taxed_dca,
)


def test_withholding_and_reinvested_dividend_add_to_basis() -> None:
    # Given: a 10% ordinary distribution after the purchase, then 10% price growth.
    closes = pd.DatetimeIndex(
        ["2025-01-30 06:00", "2025-01-31 06:00", "2025-02-01 06:00",
         "2025-02-04 06:00", "2025-02-05 06:00", "2025-02-06 06:00"],
        tz="Asia/Seoul",
    )
    etf = pd.DataFrame(
        {"ret": [0, 0, 0, 0, .10, .10], "retx": [0, 0, 0, 0, 0, .10]},
        index=closes,
    )
    fx = pd.Series(
        [1000.0] * 7,
        index=closes.append(pd.DatetimeIndex(["2025-02-08 06:00"], tz="Asia/Seoul")),
    )

    # When: all units are sold and settled with no gain exemption.
    result = run_taxed_dca(
        TaxMarketData(etf, fx, pd.DataFrame({
            "ex_date": ["2025-02-04"], "pay_date": ["2025-02-04"],
        })),
        TaxDcaPlan(DcaPlan("2025-02-01"), "2025-02-07", annual_gain_exemption_krw=0),
    )

    # Then: US withholding removes 15k, and only 108.5k of price gain is taxable.
    assert result.gross_dividends_krw == pytest.approx(100_000)
    assert result.us_withheld_krw == pytest.approx(15_000)
    assert result.acquisition_basis_krw == pytest.approx(1_000_000)
    assert result.reinvestment_basis_krw == pytest.approx(85_000)
    assert result.after_us_terminal_krw == pytest.approx(1_193_500)
    assert result.disposal_gain_krw == pytest.approx(108_500)
    assert result.conditional_capital_tax_krw == pytest.approx(23_870)
    assert result.after_conditional_capital_tax_krw == pytest.approx(1_169_630)


def test_gain_uses_distinct_settlement_exchange_rates_and_annual_exemption() -> None:
    # Given: no dividends and a flat USD share price, but KRW weakens after purchase.
    closes = pd.DatetimeIndex(
        ["2025-01-30 06:00", "2025-01-31 06:00", "2025-02-01 06:00",
         "2025-02-04 06:00", "2025-02-05 06:00", "2025-02-06 06:00"],
        tz="Asia/Seoul",
    )
    etf = pd.DataFrame({"ret": [0.0] * 6, "retx": [0.0] * 6}, index=closes)
    fx = pd.Series(
        [1000, 1000, 1000, 1000, 1200, 1200, 1500],
        index=closes.append(pd.DatetimeIndex(["2025-02-08 06:00"], tz="Asia/Seoul")),
        dtype=float,
    )

    # When: the share is valued at the sale settlement FX, with the current deduction.
    result = run_taxed_dca(
        TaxMarketData(etf, fx, pd.DataFrame(columns=["ex_date", "pay_date"])),
        TaxDcaPlan(DcaPlan("2025-02-01"), "2025-02-07"),
    )

    # Then: KRW gain exists despite zero USD price return, but stays below 2.5m.
    assert result.acquisition_basis_krw == pytest.approx(1_200_000)
    assert result.disposal_gain_krw == pytest.approx(300_000)
    assert result.conditional_capital_tax_krw == 0
    assert result.after_us_terminal_krw == pytest.approx(1_500_000)


def test_dividend_paid_after_sale_is_2026_income_and_not_capital_gain() -> None:
    closes = pd.DatetimeIndex(
        ["2025-01-30 06:00", "2025-01-31 06:00", "2025-02-01 06:00",
         "2025-02-04 06:00", "2025-02-05 06:00", "2025-02-06 06:00"],
        tz="Asia/Seoul",
    )
    etf = pd.DataFrame(
        {"ret": [0, 0, 0, 0, .10, 0], "retx": [0, 0, 0, 0, 0, 0]}, index=closes
    )
    fx = pd.Series(
        [1000.0] * 8,
        index=closes.append(
            pd.DatetimeIndex(["2025-02-08 06:00", "2026-01-06 06:00"], tz="Asia/Seoul")
        ),
    )
    market = TaxMarketData(
        etf, fx, pd.DataFrame({"ex_date": ["2025-02-04"], "pay_date": ["2026-01-05"]})
    )

    result = run_taxed_dca(
        market, TaxDcaPlan(DcaPlan("2025-02-01"), "2025-02-07", annual_gain_exemption_krw=0)
    )

    assert result.yearly_dividend_krw.index.tolist() == [2026]
    assert result.dividends_after_sale_krw == pytest.approx(85_000)
    assert result.reinvestment_basis_krw == 0
    assert result.disposal_gain_krw == 0
    assert result.conditional_capital_tax_krw == 0
    assert result.after_us_terminal_krw == pytest.approx(1_085_000)


@pytest.mark.parametrize(
    ("us_date", "sessions"),
    [("2017-09-01", 3), ("2017-09-05", 2),
     ("2024-05-24", 2), ("2024-05-28", 1)],
)
def test_us_etf_settlement_cycle_changes_at_effective_date(
    us_date: str, sessions: int
) -> None:
    assert _settlement_sessions(pd.Timestamp(us_date, tz="America/New_York")) == sessions
