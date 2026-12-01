import pytest

from omq.engine.financial_income import (
    FinancialIncomeAssumptions,
    financial_income_tax,
)


def test_broker_withholding_offset_below_threshold() -> None:
    result = financial_income_tax(10_000_000, 1_500_000, FinancialIncomeAssumptions())

    assert result.aggregate_financial_krw == 10_000_000
    assert not result.exceeds_20m
    assert not result.return_required
    assert result.additional_korean_tax_krw == 0


def test_other_income_makes_over_threshold_financial_tax_progressive() -> None:
    result = financial_income_tax(
        30_000_000, 4_500_000,
        FinancialIncomeAssumptions(other_comprehensive_krw=60_000_000),
    )

    assert result.exceeds_20m
    assert result.return_required
    assert result.national_assessment_increment_krw == pytest.approx(5_200_000)
    assert result.foreign_tax_offset_or_credit_krw == pytest.approx(4_500_000)
    assert result.additional_korean_tax_krw == pytest.approx(770_000)


def test_conditional_fund_sale_income_has_no_share_gain_deduction() -> None:
    result = financial_income_tax(
        10_000_000, 1_500_000, FinancialIncomeAssumptions(),
        conditional_fund_sale_income_krw=50_000_000,
    )

    assert result.aggregate_financial_krw == 60_000_000
    assert result.national_assessment_increment_krw == pytest.approx(8_400_000)
    assert result.foreign_tax_offset_or_credit_krw == pytest.approx(1_500_000)
    assert result.additional_korean_tax_krw == pytest.approx(7_590_000)
