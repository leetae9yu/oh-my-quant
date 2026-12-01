"""Payment-date dividend withholding and conditional Korean ETF disposal tax."""

from dataclasses import dataclass, replace

import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.dca import DcaPlan, _xirr_events, run_dca


@dataclass(frozen=True, slots=True)
class TaxMarketData:
    prices: pd.DataFrame
    fx: pd.Series
    distributions: pd.DataFrame


@dataclass(frozen=True, slots=True)
class TaxDcaPlan:
    dca: DcaPlan
    sale_settlement_us_date: str
    us_dividend_withholding: float = 0.15
    conditional_kr_capital_rate: float = 0.22
    annual_gain_exemption_krw: float = 2_500_000


@dataclass(frozen=True, slots=True)
class TaxDcaResult:
    yearly_dividend_krw: pd.DataFrame
    gross_terminal_krw: float
    us_withheld_krw: float
    gross_dividends_krw: float
    acquisition_basis_krw: float
    reinvestment_basis_krw: float
    disposal_gain_krw: float
    conditional_capital_tax_krw: float
    after_us_terminal_krw: float
    after_conditional_capital_tax_krw: float
    gross_xirr: float
    after_us_xirr: float
    after_conditional_capital_tax_xirr: float
    settlement_at_kst: pd.Timestamp
    dividends_after_sale_krw: float


@dataclass(frozen=True, slots=True)
class _Simulation:
    shares_sale_usd: float
    cash_at_sale_usd: float
    later_payments: list[tuple[pd.Timestamp, float]]
    yearly: pd.DataFrame
    gross_dividend_krw: float
    us_withheld_krw: float
    purchase_basis_krw: float
    reinvestment_basis_krw: float


def _fx_at(fx: pd.Series, when: pd.Timestamp) -> float:
    index = pd.DatetimeIndex(fx.index)
    return float(fx.loc[index[int(index.searchsorted(when, side="right")) - 1]])


def _settlement_sessions(when: pd.Timestamp) -> int:
    us_day = when.tz_convert("America/New_York").date()
    if us_day < pd.Timestamp("2017-09-05").date():
        return 3
    if us_day < pd.Timestamp("2024-05-28").date():
        return 2
    return 1


def _simulate(market: TaxMarketData, ledger: pd.DataFrame, plan: TaxDcaPlan) -> _Simulation:
    etf, fx = market.prices, market.fx
    closes = pd.DatetimeIndex(etf.index)
    price = (1 + etf["retx"]).cumprod()
    prior_price = price.shift(fill_value=1.0)
    ex_dates = kst_closes(pd.DatetimeIndex(market.distributions["ex_date"]))
    pay_dates = kst_closes(pd.DatetimeIndex(market.distributions["pay_date"]))
    payment_for_ex = dict(zip(ex_dates, pay_dates, strict=True))
    orders = {
        at: plan.dca.monthly_krw / (quote * (1 + plan.dca.fx_spread))
        for at, quote in zip(ledger["buy_at_kst"], ledger["fx_krw_per_usd"], strict=True)
    }
    shares = 0.0
    cash_at_sale = 0.0
    purchase_basis = 0.0
    reinvestment_basis = 0.0
    gross_dividends = 0.0
    us_withheld = 0.0
    pending: dict[pd.Timestamp, float] = {}
    payments: list[dict[str, float]] = []

    for i, when in enumerate(closes):
        fraction = float(etf["ret"].iloc[i] - etf["retx"].iloc[i])
        if fraction > 0:
            pay_date = payment_for_ex[when]
            gross_usd = shares * float(prior_price.iloc[i]) * fraction
            payable_fx = _fx_at(fx, pay_date)
            gross_krw = gross_usd * payable_fx
            gross_dividends += gross_krw
            us_withheld += gross_krw * plan.us_dividend_withholding
            payments.append({
                "payment_year": pay_date.tz_convert("America/New_York").year,
                "gross_dividends_krw": gross_krw,
                "us_withholding_krw": gross_krw * plan.us_dividend_withholding,
            })
            pending[pay_date] = pending.get(pay_date, 0.0) + gross_usd * (
                1 - plan.us_dividend_withholding
            )

        for due in sorted(date for date in pending if date <= when):
            net_usd = pending.pop(due)
            if i == len(closes) - 1:
                cash_at_sale += net_usd
            else:
                shares += net_usd / float(price.iloc[i])
                reinvestment_basis += net_usd * float(
                    fx.loc[closes[i + _settlement_sessions(when)]]
                )

        if when in orders:
            usd = orders[when]
            shares += usd / float(price.iloc[i])
            purchase_basis += usd * float(fx.loc[closes[i + _settlement_sessions(when)]])

    later = [
        (when, amount * _fx_at(fx, when) * (1 - plan.dca.fx_spread))
        for when, amount in sorted(pending.items())
    ]
    yearly = pd.DataFrame(
        payments, columns=["payment_year", "gross_dividends_krw", "us_withholding_krw"]
    ).groupby("payment_year").sum()
    return _Simulation(
        shares_sale_usd=shares * float(price.iloc[-1]),
        cash_at_sale_usd=cash_at_sale,
        later_payments=later,
        yearly=yearly,
        gross_dividend_krw=gross_dividends,
        us_withheld_krw=us_withheld,
        purchase_basis_krw=purchase_basis,
        reinvestment_basis_krw=reinvestment_basis,
    )


def run_taxed_dca(market: TaxMarketData, plan: TaxDcaPlan) -> TaxDcaResult:
    """Reinvest dividends when paid, and reserve a conditional tax on a full sale.

    Purchase and sale FX use Compustat as a settlement-date proxy, not an
    official Korean base exchange rate. Korean dividend income tax depends on
    the investor's other income and broker withholding and is not included.
    """
    ledger = run_dca(market.prices["retx"], market.fx, plan.dca).ledger
    gross = _simulate(market, ledger, replace(plan, us_dividend_withholding=0.0))
    after_us = _simulate(market, ledger, plan)
    settlement = kst_closes(pd.DatetimeIndex([plan.sale_settlement_us_date]))[0]
    settlement_fx = float(market.fx.loc[settlement])
    spread = plan.dca.fx_spread
    gross_sale_cash = (
        (gross.shares_sale_usd + gross.cash_at_sale_usd) * settlement_fx * (1 - spread)
    )
    after_us_sale_cash = (
        (after_us.shares_sale_usd + after_us.cash_at_sale_usd)
        * settlement_fx * (1 - spread)
    )
    sale_share_proceeds = after_us.shares_sale_usd * settlement_fx
    gain = sale_share_proceeds - after_us.purchase_basis_krw - after_us.reinvestment_basis_krw
    conditional_tax = max(0.0, gain - plan.annual_gain_exemption_krw) * plan.conditional_kr_capital_rate
    after_us_receipts = [(settlement, after_us_sale_cash), *after_us.later_payments]
    gross_receipts = [(settlement, gross_sale_cash), *gross.later_payments]
    after_capital_receipts = [(settlement, after_us_sale_cash - conditional_tax),
                              *after_us.later_payments]
    fundings = ledger["funding_at_kst"]
    monthly = plan.dca.monthly_krw
    return TaxDcaResult(
        yearly_dividend_krw=after_us.yearly,
        gross_terminal_krw=sum(value for _, value in gross_receipts),
        us_withheld_krw=after_us.us_withheld_krw,
        gross_dividends_krw=after_us.gross_dividend_krw,
        acquisition_basis_krw=after_us.purchase_basis_krw,
        reinvestment_basis_krw=after_us.reinvestment_basis_krw,
        disposal_gain_krw=gain,
        conditional_capital_tax_krw=conditional_tax,
        after_us_terminal_krw=sum(value for _, value in after_us_receipts),
        after_conditional_capital_tax_krw=sum(value for _, value in after_capital_receipts),
        gross_xirr=_xirr_events(fundings, monthly, gross_receipts),
        after_us_xirr=_xirr_events(fundings, monthly, after_us_receipts),
        after_conditional_capital_tax_xirr=_xirr_events(
            fundings, monthly, after_capital_receipts
        ),
        settlement_at_kst=settlement,
        dividends_after_sale_krw=sum(value for _, value in after_us.later_payments),
    )
