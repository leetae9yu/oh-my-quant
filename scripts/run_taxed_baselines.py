"""Run dividend-withholding and conditional Korean capital-tax DCA scenarios.

Usage: uv run python scripts/run_taxed_baselines.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.dca import DcaPlan
from omq.engine.financial_income import (
    FinancialIncomeAssumptions,
    financial_income_tax,
)
from omq.engine.taxed_dca import TaxDcaPlan, TaxMarketData, run_taxed_dca

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "baseline"
OUT.mkdir(parents=True, exist_ok=True)

raw_etf = pd.read_parquet(ROOT / "data/raw/crsp_etf_daily.parquet")
raw_distributions = pd.read_parquet(ROOT / "data/raw/crsp_etf_distributions.parquet")
raw_fx = pd.read_parquet(ROOT / "data/raw/fx_gbp_daily.parquet")
panel = pd.read_parquet(ROOT / "data/processed/returns_usd.parquet")
actual_fx = raw_fx.loc[raw_fx["exrattpd"] == "AR"].pivot(
    index="date", columns="tocurd", values="exratd"
)
usdkrw = actual_fx["KRW"].div(actual_fx["USD"])
usdkrw.index = kst_closes(pd.DatetimeIndex(usdkrw.index))
usdkrw = usdkrw.reindex(usdkrw.index.union(panel.index)).sort_index().ffill()

rows = []
annual = []
for period, first_month in (("1999-2025", "1999-05-01"), ("2007-2025", "2007-06-01")):
    for ticker, permno, sleeve in (("SPY", 84398, "SPX"), ("QQQ", 86755, "NDX")):
        etf = raw_etf.loc[raw_etf["permno"] == permno].set_index("date")[["ret", "retx"]]
        etf.index = kst_closes(pd.DatetimeIndex(etf.index))
        etf = etf.reindex(panel.index)
        if not np.allclose(etf["ret"].to_numpy(dtype=float), panel[sleeve].to_numpy(dtype=float)):
            raise RuntimeError("Raw ETF returns do not match the current processed panel")
        payouts = raw_distributions.loc[
            raw_distributions["permno"] == permno, ["ex_date", "pay_date"]
        ]
        market = TaxMarketData(etf, usdkrw, payouts)
        for us_rate in (0.15, 0.30):
            tax_plan = TaxDcaPlan(
                DcaPlan(first_month, monthly_krw=500_000),
                sale_settlement_us_date="2026-01-02",
                us_dividend_withholding=us_rate,
            )
            result = run_taxed_dca(market, tax_plan)
            dividend_2026_gross, dividend_2026_us_tax = (
                result.yearly_dividend_krw.reindex([2026], fill_value=0.0)[
                    ["gross_dividends_krw", "us_withholding_krw"]
                ].to_numpy(dtype=float)[0]
            )
            fund_sale_financial_income = max(0.0, result.disposal_gain_krw)
            sale_as_fund_income = {
                f"conditional_fund_dividend_tax_other_{other // 1_000_000}m_krw":
                    financial_income_tax(
                        float(dividend_2026_gross),
                        float(dividend_2026_us_tax),
                        FinancialIncomeAssumptions(other_comprehensive_krw=other),
                        conditional_fund_sale_income_krw=fund_sale_financial_income,
                    ).additional_korean_tax_krw
                for other in (0, 50_000_000, 100_000_000)
            }
            rows.append({
                "period": period,
                "ticker": ticker,
                "monthly_krw": tax_plan.dca.monthly_krw,
                "us_withholding_rate": us_rate,
                "sale_settlement_kst": result.settlement_at_kst,
                "sale_tax_year": 2026,
                "gross_sale_krw": result.gross_terminal_krw,
                "gross_xirr": result.gross_xirr,
                "dividend_gross_krw": result.gross_dividends_krw,
                "us_withheld_krw_payment_fx_proxy": result.us_withheld_krw,
                "dividends_paid_after_sale_krw": result.dividends_after_sale_krw,
                "purchase_basis_krw_proxy": result.acquisition_basis_krw,
                "reinvestment_basis_krw_proxy": result.reinvestment_basis_krw,
                "conditional_disposal_gain_krw": result.disposal_gain_krw,
                "conditional_cg_tax_krw": result.conditional_capital_tax_krw,
                "conditional_fund_sale_dividend_income_proxy_krw":
                    fund_sale_financial_income,
                "after_us_sale_and_receivables_krw": result.after_us_terminal_krw,
                "after_us_xirr": result.after_us_xirr,
                "after_conditional_cg_and_receivables_krw":
                    result.after_conditional_capital_tax_krw,
                "after_conditional_cg_xirr": result.after_conditional_capital_tax_xirr,
                **sale_as_fund_income,
            })
            if us_rate == 0.15:
                dividend_years = result.yearly_dividend_krw.reset_index()
                dividend_years.insert(0, "period", period)
                dividend_years.insert(1, "ticker", ticker)
                dividend_years["exceeds_20m_no_other_financial"] = (
                    dividend_years["gross_dividends_krw"] > 20_000_000
                )
                dividend_years["conditional_korean_additional_no_other_income_krw"] = [
                    financial_income_tax(
                        float(gross), float(withheld), FinancialIncomeAssumptions()
                    ).additional_korean_tax_krw
                    for gross, withheld in zip(
                        dividend_years["gross_dividends_krw"],
                        dividend_years["us_withholding_krw"],
                        strict=True,
                    )
                ]
                annual.append(dividend_years)

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "tax_scenarios.csv", index=False, encoding="utf-8-sig")
dividends = pd.concat(annual, ignore_index=True)
dividends.to_csv(OUT / "annual_dividend_summary.csv", index=False, encoding="utf-8-sig")
print(summary.loc[summary.us_withholding_rate == 0.15].to_string(
    index=False, float_format=lambda value: f"{value:,.4f}"
))
print("\nAnnual dividend threshold checks:")
print(dividends.loc[dividends.gross_dividends_krw > 20_000_000,
                    ["period", "ticker", "payment_year", "gross_dividends_krw"]].to_string(index=False))
print("\nOutputs:", OUT / "tax_scenarios.csv", OUT / "annual_dividend_summary.csv")
