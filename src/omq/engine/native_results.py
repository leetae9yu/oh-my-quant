"""Native ledger output and the existing portfolio risk/financial-income rules."""

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.engine.dca import _xirr_events
from omq.engine.financial_income import FinancialIncomeAssumptions, financial_income_tax
from omq.engine.native_accounting import NativeBook
from omq.engine.native_decisions import (
    DecisionAudit, ExecutionAudit, NativeCashflow, NativePlan,
)
from omq.engine.portfolio_dca import PortfolioMarket, PortfolioResult


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeResult(PortfolioResult):
    """PortfolioResult-compatible metrics plus mandatory native audit surfaces.

    ``daily_cash`` distinguishes assets from the matching tax liability;
    ``nav_krw`` and weights exclude the reserved tax. Pending purchases are
    information only: their shares are already in securities NAV.
    TWR deducts literal deposits, unlike the legacy FX-rescaled flow proxy.
    ``terminal_krw`` retains legacy semantics (before separately dated Korean
    dividend-tax outflows); ``cashflows``/XIRR include those outflows.
    """

    daily_cash: pd.DataFrame
    daily_nav_krw: pd.Series
    cashflows: tuple[NativeCashflow, ...]
    decisions: tuple[DecisionAudit, ...]
    executions: tuple[ExecutionAudit, ...]


def finish_result(
    market: PortfolioMarket, plan: NativePlan, book: NativeBook,
    fundings: list[pd.Timestamp], start: int, liq: int, settle: pd.Timestamp,
    values: NDArray[np.float64], flows: NDArray[np.float64],
    weights: NDArray[np.float64], cash_rows: list[dict[str, float]],
    final_weights: dict[str, float], sale_net: float,
    later: list[tuple[pd.Timestamp, float]], decisions: list[DecisionAudit],
) -> NativeResult:
    korean_outflows: list[tuple[pd.Timestamp, float]] = []
    if plan.korean_dividend_tax:
        for year, gross in sorted(book.annual_dividends.items()):
            tax = financial_income_tax(
                gross, gross * plan.us_dividend_withholding,
                FinancialIncomeAssumptions(other_comprehensive_krw=plan.other_comprehensive_krw),
            ).additional_korean_tax_krw
            if tax > 0:
                korean_outflows.append((
                    pd.Timestamp(f"{year + 1}-05-31 09:00", tz="Asia/Seoul"), -tax,
                ))
    receipts = [(settle, sale_net), *later, *korean_outflows]
    daily = (values[1:] - flows[1:]) / values[:-1] - 1
    wealth = np.concatenate(([1.0], np.cumprod(1 + daily)), dtype=np.float64)
    closes = market.closes[start:liq + 1]
    us_years = closes[1:].tz_convert("America/New_York").year.to_numpy()
    starts = np.flatnonzero(np.concatenate(([True], us_years[1:] != us_years[:-1])))
    annual_mdds: list[float] = []
    for first, last in zip(starts, [*map(int, starts[1:]), len(daily)], strict=True):
        annual = np.concatenate(([1.0], np.cumprod(1 + daily[first:last])), dtype=np.float64)
        annual_mdds.append(float((annual / np.maximum.accumulate(annual) - 1).min()))
    years = (closes[-1] - closes[0]).total_seconds() / (86400 * 365.2425)
    tail = np.sort(daily)[:max(1, ceil(len(daily) * 0.05))]
    cashflows = [
        *(NativeCashflow(at, -plan.monthly_krw, "contribution") for at in fundings),
        NativeCashflow(settle, sale_net, "liquidation"),
        *(NativeCashflow(at, amount, "late_dividend") for at, amount in later),
        *(NativeCashflow(at, amount, "dividend_tax") for at, amount in korean_outflows),
    ]
    return NativeResult(
        contributions=len(fundings), paid_krw=len(fundings) * plan.monthly_krw,
        liquidation_at_kst=closes[-1], settlement_at_kst=settle,
        sale_proceeds_krw=book.terminal_proceeds,
        capital_gain_krw=sum(book.annual_gains.values()),
        capital_gains_tax_krw=sum(book.annual_tax.values()),
        dividends_after_sale_krw=sum(amount for _, amount in later),
        korean_dividend_tax_krw=-sum(amount for _, amount in korean_outflows),
        terminal_krw=sale_net + sum(amount for _, amount in later),
        xirr=_xirr_events(pd.Series(fundings), plan.monthly_krw, receipts),
        twr_cagr=float(wealth.item(-1) ** (1 / years) - 1) if years > 0 else 0.0,
        vol=float(daily.std(ddof=1) * sqrt(252)) if len(daily) > 1 else 0.0,
        mdd=float((wealth / np.maximum.accumulate(wealth) - 1).min()),
        mean_annual_mdd=float(np.mean(annual_mdds)) if annual_mdds else 0.0,
        cvar95=float(tail.mean()) if len(tail) else 0.0,
        gross_dividends_krw=sum(book.annual_dividends.values()),
        us_withheld_krw=sum(book.annual_dividends.values()) * plan.us_dividend_withholding,
        max_annual_dividends_krw=max(book.annual_dividends.values(), default=0.0),
        final_weights=final_weights,
        realized_gain_by_year_krw=dict(book.annual_gains),
        capital_gains_tax_by_year_krw=dict(book.annual_tax),
        rebalance_sale_proceeds_krw=book.interim_proceeds,
        daily_twr_krw=pd.Series(daily, index=closes[1:], name="daily_twr_krw"),
        daily_weights=pd.DataFrame(weights, index=closes, columns=market.tickers),
        average_nav_krw=float(values.mean()),
        daily_cash=pd.DataFrame(cash_rows, index=closes),
        daily_nav_krw=pd.Series(values, index=closes, name="nav_krw"),
        cashflows=tuple(sorted(cashflows, key=lambda flow: flow.at_kst)),
        decisions=tuple(decisions), executions=tuple(book.audit),
    )
