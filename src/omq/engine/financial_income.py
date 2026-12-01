"""Conditional 2026 Korean financial-income tax with other income supplied."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FinancialIncomeAssumptions:
    other_financial_krw: float = 0
    other_comprehensive_krw: float = 0
    income_deductions_krw: float = 1_500_000
    domestic_broker_withholding_recorded: bool = True


@dataclass(frozen=True, slots=True)
class FinancialIncomeTax:
    aggregate_financial_krw: float
    exceeds_20m: bool
    return_required: bool
    national_assessment_increment_krw: float
    foreign_tax_offset_or_credit_krw: float
    additional_korean_tax_krw: float


_BANDS = (
    (14_000_000, .06), (50_000_000, .15), (88_000_000, .24),
    (150_000_000, .35), (300_000_000, .38), (500_000_000, .40),
    (1_000_000_000, .42), (float("inf"), .45),
)


def _progressive(tax_base: float) -> float:
    remaining = max(0.0, tax_base)
    previous = 0.0
    tax = 0.0
    for ceiling, rate in _BANDS:
        taxed = min(remaining, ceiling - previous)
        tax += taxed * rate
        remaining -= taxed
        previous = ceiling
        if remaining <= 0:
            break
    return tax


def _national_assessment(financial: float, assumptions: FinancialIncomeAssumptions) -> float:
    base_other = _progressive(
        assumptions.other_comprehensive_krw - assumptions.income_deductions_krw
    )
    if financial <= 20_000_000:
        return .14 * financial + base_other
    comprehensive = 2_800_000 + _progressive(
        financial - 20_000_000 + assumptions.other_comprehensive_krw
        - assumptions.income_deductions_krw
    )
    separate_comparison = .14 * financial + base_other
    return max(comprehensive, separate_comparison)


def financial_income_tax(
    etf_dividends_krw: float,
    us_withheld_krw: float,
    assumptions: FinancialIncomeAssumptions,
    conditional_fund_sale_income_krw: float = 0,
) -> FinancialIncomeTax:
    """Incremental national/local tax, with a bounded US dividend tax credit.

    Sale income is included only for the hypothetical non-company-form ETF
    dividend-income branch. Domestic withholding after foreign-tax offset is
    assumed to be zero; a broker's actual withholding statement controls.
    """
    etf_income = etf_dividends_krw + max(0.0, conditional_fund_sale_income_krw)
    financial = assumptions.other_financial_krw + etf_income
    national_total = _national_assessment(financial, assumptions)
    national_without_etf = _national_assessment(
        assumptions.other_financial_krw, assumptions
    )
    incremental = max(0.0, national_total - national_without_etf)
    taxable_total = max(
        1.0, financial + assumptions.other_comprehensive_krw
        - assumptions.income_deductions_krw,
    )
    credit_limit = national_total * etf_income / taxable_total
    foreign_offset = min(us_withheld_krw, credit_limit, incremental)
    national_due = incremental - foreign_offset
    return FinancialIncomeTax(
        aggregate_financial_krw=financial,
        exceeds_20m=financial > 20_000_000,
        return_required=financial > 20_000_000
        or not assumptions.domestic_broker_withholding_recorded,
        national_assessment_increment_krw=incremental,
        foreign_tax_offset_or_credit_krw=foreign_offset,
        additional_korean_tax_krw=national_due * 1.1,
    )
