"""Multi-ETF KRW DCA with buy-only or monthly sell rebalancing.

Timeline per month: KRW funding at the first KST weekday 09:00, FX from a
lagged US session, purchase at the next US close. Allocation decisions use the
previous close only. Net distributions are reinvested into held ETFs on the
payment date. The whole portfolio is sold at the last US close of the final
month; Korean capital-gains tax nets settled gains and losses within each year.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from omq.data.panel import kst_closes
from omq.engine.dca import _xirr_events
from omq.engine.financial_income import FinancialIncomeAssumptions, financial_income_tax
from omq.engine.taxed_dca import _settlement_sessions

_US_BUSINESS_DAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())
_YEAR_SECONDS = 86400 * 365.2425
Rebalance = Literal["pro_rata", "buy_underweight", "sell_rebalance"]


@dataclass(frozen=True, slots=True)
class PortfolioMarket:
    closes: pd.DatetimeIndex
    tickers: tuple[str, ...]
    price: np.ndarray
    dividend: np.ndarray
    payment: Mapping[tuple[int, int], pd.Timestamp]
    fx_index: np.ndarray
    fx_values: np.ndarray
    fx_close: np.ndarray


@dataclass(frozen=True, slots=True)
class PortfolioPlan:
    weights: Mapping[str, float]
    first_month: str
    last_month: str
    monthly_krw: float = 500_000
    rebalance: Rebalance = "buy_underweight"
    fx_quote_lag_sessions: int = 1
    us_dividend_withholding: float = 0.15
    capital_gains_rate: float = 0.22
    annual_gain_exemption_krw: float = 2_500_000
    korean_dividend_tax: bool = True
    other_comprehensive_krw: float = 0.0
    monthly_weights: Mapping[str, Mapping[str, float]] | None = None
    transaction_cost: float = 0.0
    fx_spread: float = 0.0
    sell_band: float = 0.0
    # sell_rebalance may only sell these tickers; None allows every ticker.
    sellable: tuple[str, ...] | None = None
    # At each December funding close, sell and rebuy the same shares to realize
    # gains up to the unused annual exemption (assumes no Korean wash-sale rule).
    harvest_exemption: bool = False
    record_weights: bool = False


@dataclass(frozen=True, slots=True)
class PortfolioResult:
    """KRW tax is reserved from settled sales, not counted as investor funding.

    Sale proceeds and final_weights describe the final liquidation only. Annual
    gains and tax include interim sales and the final sale, by US settlement
    calendar year. terminal_krw is final settled cash net of all capital tax,
    plus distributions payable after liquidation; XIRR dates it accordingly.
    daily_twr_krw is the pre-liquidation risk path after interim tax reserves,
    excluding deposits and the tax created by the final liquidation.
    """

    contributions: int
    paid_krw: float
    liquidation_at_kst: pd.Timestamp
    settlement_at_kst: pd.Timestamp
    sale_proceeds_krw: float
    capital_gain_krw: float
    capital_gains_tax_krw: float
    dividends_after_sale_krw: float
    korean_dividend_tax_krw: float
    terminal_krw: float
    xirr: float
    twr_cagr: float
    vol: float
    mdd: float
    mean_annual_mdd: float
    cvar95: float
    gross_dividends_krw: float
    us_withheld_krw: float
    max_annual_dividends_krw: float
    final_weights: dict[str, float]
    realized_gain_by_year_krw: dict[int, float]
    capital_gains_tax_by_year_krw: dict[int, float]
    rebalance_sale_proceeds_krw: float
    daily_twr_krw: pd.Series
    # Invested shares only; receivables and unsettled cash are the residual.
    daily_weights: pd.DataFrame | None = None
    average_nav_krw: float = 0.0


def strict_spy_qqq_gates(
    candidate: PortfolioResult, spy: PortfolioResult, qqq: PortfolioResult,
) -> tuple[bool, bool, bool, bool]:
    """Exceed QQQ after-tax XIRR with strictly lower KRW risk than SPY."""
    return (
        candidate.xirr > qqq.xirr,
        candidate.vol < spy.vol,
        candidate.mdd > spy.mdd,
        candidate.cvar95 > spy.cvar95,
    )


def make_market(
    price_returns: pd.DataFrame,
    total_returns: pd.DataFrame,
    fx: pd.Series,
    pay_dates: Mapping[str, pd.DataFrame],
) -> PortfolioMarket:
    closes = pd.DatetimeIndex(price_returns.index)
    tickers = tuple(str(column) for column in price_returns.columns)
    retx = price_returns.to_numpy(dtype=float)
    price = np.cumprod(1 + np.nan_to_num(retx), axis=0)
    price[np.isnan(retx)] = np.nan
    dividend = np.nan_to_num(total_returns[list(tickers)].to_numpy(dtype=float) - retx)
    if (dividend < -1e-12).any():
        raise ValueError("Total return below price return: negative distribution")
    dividend[dividend < 1e-12] = 0.0

    payment: dict[tuple[int, int], pd.Timestamp] = {}
    for asset, ticker in enumerate(tickers):
        table = pay_dates.get(ticker)
        mapping: dict[pd.Timestamp, pd.Timestamp] = {}
        if table is not None and len(table):
            mapping = dict(zip(
                kst_closes(pd.DatetimeIndex(table["ex_date"])),
                kst_closes(pd.DatetimeIndex(table["pay_date"])),
                strict=True,
            ))
        for t in map(int, np.flatnonzero(dividend[:, asset])):
            if closes[t] not in mapping:
                raise ValueError(f"{ticker} distribution at {closes[t]} has no payment date")
            payment[(t, asset)] = mapping[closes[t]]

    fx = fx.dropna().sort_index()
    fx_index = _utc_ns(pd.DatetimeIndex(fx.index))
    fx_values = fx.to_numpy(dtype=float)
    positions = np.searchsorted(fx_index, _utc_ns(closes), side="right") - 1
    if (positions < 0).any():
        raise ValueError("FX data starts after the first close")
    return PortfolioMarket(
        closes, tickers, price, dividend, payment, fx_index, fx_values, fx_values[positions]
    )


def _utc_ns(index: pd.DatetimeIndex) -> np.ndarray:
    naive = index.tz_convert("UTC").tz_localize(None)
    return naive.to_numpy(dtype="datetime64[ns]").view(np.int64)


def _fx_asof(market: PortfolioMarket, when: pd.Timestamp) -> float:
    return float(market.fx_values[int(np.searchsorted(market.fx_index, when.value, "right")) - 1])


def settlement_us_day(when: pd.Timestamp) -> pd.Timestamp:
    """US bank-settlement date after an ETF trade, respecting historic T+n."""
    us_day = when.tz_convert("America/New_York").normalize().tz_localize(None)
    return us_day + _settlement_sessions(when) * _US_BUSINESS_DAY


def _settlement(market: PortfolioMarket, t: int) -> pd.Timestamp:
    sessions = _settlement_sessions(market.closes[t])
    if t + sessions < len(market.closes):
        return market.closes[t + sessions]
    return kst_closes(pd.DatetimeIndex([settlement_us_day(market.closes[t])]))[0]


def _harvest(
    market: PortfolioMarket, plan: PortfolioPlan, t: int,
    shares: np.ndarray, basis: np.ndarray,
    annual_gains: dict[int, float], annual_tax: dict[int, float],
) -> None:
    """Sell and rebuy at close t, realizing gains up to the unused exemption.

    Both legs pay the transaction cost; the sale settles in its US year and the
    rebuy basis is the same settlement-date KRW value, so tax stays unchanged
    while the exemption is unused. Mutates shares, basis and the year ledgers.
    """
    settle = _settlement(market, t)
    year = settle.tz_convert("America/New_York").year
    room = plan.annual_gain_exemption_krw - annual_gains.get(year, 0.0)
    if room <= 0:
        return
    fx = _fx_asof(market, settle)
    now = market.price[t]
    net_value = np.nan_to_num(shares * now) * (1 - plan.transaction_cost) * fx
    gains = np.maximum(net_value - basis, 0.0)
    if gains.sum() <= 0:
        return
    fraction = min(1.0, room / float(gains.sum()))
    sold = np.where(gains > 0, fraction, 0.0)
    proceeds_krw = net_value * sold
    removed = basis * sold
    rebuy_shares = np.divide(
        proceeds_krw / fx / (1 + plan.transaction_cost), now,
        out=np.zeros_like(shares), where=sold > 0,
    )
    shares -= shares * sold
    shares += rebuy_shares
    basis -= removed
    basis += proceeds_krw
    annual_gains[year] = annual_gains.get(year, 0.0) + float(
        (proceeds_krw - removed).sum()
    )
    annual_tax[year] = max(
        0.0, annual_gains[year] - plan.annual_gain_exemption_krw
    ) * plan.capital_gains_rate


def run_portfolio_dca(market: PortfolioMarket, plan: PortfolioPlan) -> PortfolioResult:
    if not 0 <= plan.transaction_cost < 1:
        raise ValueError("Transaction cost must be in [0, 1)")
    if not 0 <= plan.fx_spread < 1:
        raise ValueError("FX spread must be in [0, 1)")
    if not 0 <= plan.sell_band < 1:
        raise ValueError("Sell band must be in [0, 1)")
    unknown = set(plan.weights) - set(market.tickers)
    if unknown:
        raise ValueError(f"Unknown tickers: {sorted(unknown)}")
    weights = np.array([plan.weights.get(ticker, 0.0) for ticker in market.tickers])
    if (weights < 0).any() or abs(weights.sum() - 1) > 1e-9:
        raise ValueError("Weights must be non-negative and sum to 1")

    closes, price, k = market.closes, market.price, len(market.tickers)
    months = pd.date_range(plan.first_month, plan.last_month, freq="MS")
    fundings = [
        (day + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for day in months
    ]
    month_after = (months[-1] + pd.offsets.MonthBegin(1)).tz_localize("America/New_York")
    liq = int(closes.searchsorted(month_after.tz_convert("Asia/Seoul"), side="left")) - 1
    orders: dict[int, tuple[float, np.ndarray]] = {}
    for funding in fundings:
        buy = int(closes.searchsorted(funding, side="right"))
        quote = buy - 1 - plan.fx_quote_lag_sessions
        if buy > liq or quote < 0:
            raise ValueError(f"Funding {funding} falls outside the market data")
        target = (
            plan.weights if plan.monthly_weights is None
            else plan.monthly_weights[funding.strftime("%Y-%m")]
        )
        unknown = set(target) - set(market.tickers)
        active_weights = np.array([target.get(ticker, 0.0) for ticker in market.tickers])
        if unknown or (active_weights < 0).any() or abs(active_weights.sum() - 1) > 1e-9:
            raise ValueError(f"Invalid monthly weights for {funding:%Y-%m}: {target}")
        orders[buy] = (
            plan.monthly_krw / (float(market.fx_close[quote]) * (1 + plan.fx_spread)),
            active_weights,
        )

    withholding = plan.us_dividend_withholding
    shares = np.zeros(k)
    basis = np.zeros(k)
    receivable = np.zeros(k)
    due_at: dict[int, np.ndarray] = {}
    later: list[tuple[pd.Timestamp, float]] = []
    payments: list[tuple[int, float]] = []
    cash_at_sale = 0.0
    cash_usd = 0.0
    reserve_krw = 0.0
    annual_gains: dict[int, float] = {}
    annual_tax: dict[int, float] = {}
    pending_sales: list[tuple[pd.Timestamp, float, float]] = []
    interim_proceeds = 0.0
    cost = plan.transaction_cost
    active_target = weights
    unknown_sellable = set(plan.sellable or ()) - set(market.tickers)
    if unknown_sellable:
        raise ValueError(f"Unknown sellable tickers: {sorted(unknown_sellable)}")
    can_sell = (
        np.ones(k, dtype=bool) if plan.sellable is None
        else np.array([ticker in plan.sellable for ticker in market.tickers])
    )
    start = min(orders)
    values = np.zeros(liq - start + 1)
    flows = np.zeros(liq - start + 1)
    recorded_weights = np.zeros((len(values), k)) if plan.record_weights else None

    for t in range(start, liq + 1):
        now = price[t]
        signal_shares = shares.copy()
        signal_receivable = receivable.copy()
        for asset in map(int, np.flatnonzero(market.dividend[t])):
            if shares[asset] == 0:
                continue
            gross_usd = shares[asset] * price[t - 1, asset] * market.dividend[t, asset]
            pay_at = market.payment[(t, asset)]
            payments.append((pay_at.tz_convert("America/New_York").year,
                             gross_usd * _fx_asof(market, pay_at)))
            net_usd = gross_usd * (1 - withholding)
            receivable[asset] += net_usd
            pay_pos = max(t, int(closes.searchsorted(pay_at, side="left")))
            if pay_pos > liq:
                later.append((
                    pay_at, net_usd * _fx_asof(market, pay_at) * (1 - plan.fx_spread)
                ))
            else:
                due_at.setdefault(pay_pos, np.zeros(k))[asset] += net_usd

        due = due_at.pop(t, None)
        if due is not None and (plan.rebalance != "sell_rebalance" or t not in orders):
            receivable -= due
            if t == liq:
                cash_at_sale += float(due.sum())
            else:
                reinvest = np.where(
                    (shares > 0) if plan.rebalance == "sell_rebalance" else due > 0,
                    due, 0.0,
                )
                cash_usd += float((due - reinvest).sum())
                shares += np.divide(reinvest / (1 + cost), now, out=np.zeros(k), where=reinvest > 0)
                basis += reinvest * _fx_asof(market, _settlement(market, t))

        # Matured sales can fund this close; a sale made below cannot.
        for settle, amount, removed in list(pending_sales):
            if settle >= closes[t]:
                continue
            pending_sales.remove((settle, amount, removed))
            fx = _fx_asof(market, settle)
            year = settle.tz_convert("America/New_York").year
            prior_tax = annual_tax.get(year, 0.0)
            annual_gains[year] = annual_gains.get(year, 0.0) + amount * fx - removed
            annual_tax[year] = max(
                0.0, annual_gains[year] - plan.annual_gain_exemption_krw
            ) * plan.capital_gains_rate
            change = annual_tax[year] - prior_tax
            reserve_krw += change
            cash_usd += amount - change / fx
            interim_proceeds += amount * fx

        order = orders.get(t)
        if order is not None:
            usd, weights = order
            if plan.rebalance == "sell_rebalance":
                active_target = weights
                # Signal and sale size use the completed close before funding.
                held = np.nan_to_num(signal_shares * price[t - 1]) + signal_receivable
                pending_usd = sum(amount for _, amount, _ in pending_sales)
                total = held.sum() + cash_usd + pending_usd + usd
                target = weights * total
                sell = np.divide(
                    np.maximum(held - target - plan.sell_band * total, 0.0), price[t - 1],
                    out=np.zeros(k), where=price[t - 1] > 0,
                )
                sell = np.where(can_sell, np.minimum(sell, shares), 0.0)
                if np.isnan(now[sell > 0]).any():
                    raise ValueError(f"Selling an unlisted ETF at {closes[t]}")
                fraction = np.divide(sell, shares, out=np.zeros(k), where=shares > 0)
                removed_basis = basis * fraction
                shares -= sell
                basis -= removed_basis
                gross = np.nan_to_num(sell * now)
                if gross.sum() > 0:
                    pending_sales.append(
                        (_settlement(market, t), float(gross.sum() * (1 - cost)),
                         float(removed_basis.sum()))
                    )
                deficit = np.maximum(target - np.nan_to_num(shares * price[t - 1]), 0.0)
                spend = usd + cash_usd
                alloc = spend * deficit / deficit.sum() if deficit.sum() > 0 else weights * spend
                cash_usd = 0.0
            elif plan.rebalance == "pro_rata" or t == start:
                alloc = weights * usd
            else:
                held = np.nan_to_num(shares * price[t - 1]) + receivable
                deficit = np.maximum(weights * (held.sum() + usd) - held, 0.0)
                alloc = usd * deficit / deficit.sum()
            if np.isnan(now[alloc > 0]).any():
                raise ValueError(f"Buying an unlisted ETF at {closes[t]}")
            shares += np.divide(alloc / (1 + cost), now, out=np.zeros(k), where=alloc > 0)
            basis += alloc * _fx_asof(market, _settlement(market, t))
            flows[t - start] = usd * market.fx_close[t] * (1 + plan.fx_spread)
            if plan.harvest_exemption and closes[t].month == 12 and t < liq:
                _harvest(
                    market, plan, t, shares, basis, annual_gains, annual_tax,
                )

        if due is not None and plan.rebalance == "sell_rebalance" and order is not None:
            receivable -= due
            if t == liq:
                cash_at_sale += float(due.sum())
            else:
                reinvest = np.where((shares > 0) & (active_target > 0), due, 0.0)
                cash_usd += float((due - reinvest).sum())
                shares += np.divide(
                    reinvest / (1 + cost), now, out=np.zeros(k), where=reinvest > 0
                )
                basis += reinvest * _fx_asof(market, _settlement(market, t))

        # Settlement is modeled at the close: proceeds become investable at
        # the next close, not the trade close or the settlement close.
        if plan.rebalance == "sell_rebalance" and order is None and cash_usd > 0 and t < liq:
            # Reinvest only settled, unreserved proceeds; purchases use USD
            # already obtained by a sale, with no synthetic FX conversion.
            held = np.nan_to_num(shares * now) + receivable
            deficit = np.maximum(active_target * (held.sum() + cash_usd) - held, 0.0)
            if deficit.sum() > 0:
                alloc = cash_usd * deficit / deficit.sum()
                if np.isnan(now[alloc > 0]).any():
                    raise ValueError(f"Buying an unlisted ETF at {closes[t]}")
                shares += np.divide(
                    alloc / (1 + cost), now, out=np.zeros(k), where=alloc > 0
                )
                basis += alloc * _fx_asof(market, _settlement(market, t))
                cash_usd = 0.0
        values[t - start] = (
            np.nansum(shares * now) + receivable.sum() + cash_usd
            + sum(amount for _, amount, _ in pending_sales)
        ) * market.fx_close[t]
        if recorded_weights is not None:
            recorded_weights[t - start] = (
                np.nan_to_num(shares * now) * market.fx_close[t] / values[t - start]
            )

    settle_at = _settlement(market, liq)
    settle_fx = _fx_asof(market, settle_at)
    # A rebalance on the final close settles alongside final liquidation.
    for settle, amount, removed in pending_sales:
        fx = _fx_asof(market, settle)
        year = settle.tz_convert("America/New_York").year
        prior_tax = annual_tax.get(year, 0.0)
        annual_gains[year] = annual_gains.get(year, 0.0) + amount * fx - removed
        annual_tax[year] = max(
            0.0, annual_gains[year] - plan.annual_gain_exemption_krw
        ) * plan.capital_gains_rate
        change = annual_tax[year] - prior_tax
        reserve_krw += change
        cash_usd += amount - change / fx
        interim_proceeds += amount * fx
    proceeds = np.nan_to_num(shares * price[liq]) * (1 - cost) * settle_fx
    gain = float(proceeds.sum() - basis.sum())
    year = settle_at.tz_convert("America/New_York").year
    annual_gains[year] = annual_gains.get(year, 0.0) + gain
    annual_tax[year] = max(
        0.0, annual_gains[year] - plan.annual_gain_exemption_krw
    ) * plan.capital_gains_rate
    cgt = sum(annual_tax.values())
    sale_net = (
        (float(proceeds.sum()) + (cash_at_sale + cash_usd) * settle_fx)
        * (1 - plan.fx_spread) + reserve_krw - cgt
    )

    yearly = pd.DataFrame(payments, columns=["year", "gross_krw"]).groupby("year")["gross_krw"].sum()
    korean_outflows: list[tuple[pd.Timestamp, float]] = []
    if plan.korean_dividend_tax:
        for year, gross in yearly.items():
            tax = financial_income_tax(
                float(gross), float(gross) * withholding,
                FinancialIncomeAssumptions(other_comprehensive_krw=plan.other_comprehensive_krw),
            ).additional_korean_tax_krw
            if tax > 0:
                korean_outflows.append(
                    (pd.Timestamp(f"{int(str(year)) + 1}-05-31 09:00", tz="Asia/Seoul"), -tax)
                )

    later_total = sum(amount for _, amount in later)
    receipts = [(settle_at, sale_net), *later, *korean_outflows]
    xirr = _xirr_events(pd.Series(fundings), plan.monthly_krw, receipts)

    daily = (values[1:] - flows[1:]) / values[:-1] - 1
    wealth = np.r_[1.0, np.cumprod(1 + daily)]
    us_years = closes[start + 1:liq + 1].tz_convert("America/New_York").year.to_numpy()
    year_starts = np.flatnonzero(np.r_[True, us_years[1:] != us_years[:-1]])
    annual_mdds = []
    for first, last in zip(year_starts, np.r_[year_starts[1:], len(daily)], strict=True):
        annual_wealth = np.r_[1.0, np.cumprod(1 + daily[first:last])]
        annual_mdds.append(float((annual_wealth / np.maximum.accumulate(annual_wealth) - 1).min()))
    years = (closes[liq] - closes[start]).total_seconds() / _YEAR_SECONDS
    tail = np.sort(daily)[: max(1, int(np.ceil(len(daily) * 0.05)))]
    gross_total = float(yearly.sum())
    return PortfolioResult(
        contributions=len(fundings),
        paid_krw=len(fundings) * plan.monthly_krw,
        liquidation_at_kst=closes[liq],
        settlement_at_kst=settle_at,
        sale_proceeds_krw=float(proceeds.sum()),
        capital_gain_krw=sum(annual_gains.values()),
        capital_gains_tax_krw=cgt,
        dividends_after_sale_krw=later_total,
        korean_dividend_tax_krw=-sum(amount for _, amount in korean_outflows),
        terminal_krw=sale_net + later_total,
        xirr=xirr,
        twr_cagr=float(wealth[-1] ** (1 / years) - 1),
        vol=float(np.std(daily, ddof=1) * np.sqrt(252)),
        mdd=float((wealth / np.maximum.accumulate(wealth) - 1).min()),
        mean_annual_mdd=float(np.mean(annual_mdds)),
        cvar95=float(tail.mean()),
        gross_dividends_krw=gross_total,
        us_withheld_krw=gross_total * withholding,
        max_annual_dividends_krw=float(yearly.max()) if len(yearly) else 0.0,
        final_weights={
            ticker: float(value / proceeds.sum())
            for ticker, value in zip(market.tickers, proceeds, strict=True)
        },
        realized_gain_by_year_krw=annual_gains,
        capital_gains_tax_by_year_krw=annual_tax,
        rebalance_sale_proceeds_krw=interim_proceeds,
        daily_twr_krw=pd.Series(
            daily, index=closes[start + 1:liq + 1], name="daily_twr_krw"
        ),
        daily_weights=None if recorded_weights is None else pd.DataFrame(
            recorded_weights, index=closes[start:liq + 1], columns=market.tickers,
        ),
        average_nav_krw=float(values.mean()),
    )
