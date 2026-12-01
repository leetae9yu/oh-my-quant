"""Fixed-KRW, single-ETF DCA with an explicit KST funding and FX timeline."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import root_scalar


@dataclass(frozen=True, slots=True)
class DcaPlan:
    first_month: str
    monthly_krw: float = 1_000_000
    fx_spread: float = 0.0
    fx_quote_lag_sessions: int = 1


@dataclass(frozen=True, slots=True)
class DcaResult:
    ledger: pd.DataFrame
    paid_krw: float
    terminal_krw: float
    xirr: float
    asset_cagr_krw: float
    asset_vol_krw: float
    asset_mdd_krw: float
    asset_cvar95_krw: float
    asset_cagr_usd: float
    asset_vol_usd: float
    asset_mdd_usd: float
    asset_cvar95_usd: float


def _asset_risk(daily: pd.Series, elapsed_years: float) -> tuple[float, float, float, float]:
    wealth = np.r_[1.0, (1 + daily).cumprod().to_numpy()]
    return (
        float(wealth[-1] ** (1 / elapsed_years) - 1),
        float(daily.std() * np.sqrt(252)),
        float((wealth / np.maximum.accumulate(wealth) - 1).min()),
        float(daily.nsmallest(max(1, int(np.ceil(len(daily) * 0.05)))).mean()),
    )


def _xirr_events(
    fundings: pd.Series, monthly_krw: float, receipts: list[tuple[pd.Timestamp, float]]
) -> float:
    dates = [*fundings, *(date for date, _ in receipts)]
    years = np.array([(stamp - dates[0]).total_seconds() / (86400 * 365.2425) for stamp in dates])
    flows = np.array([-monthly_krw] * len(fundings) + [amount for _, amount in receipts])

    def discounted(rate: float) -> float:
        return float(np.sum(flows * np.exp(-rate * years)))

    if discounted(0.0) >= 0:
        bracket = (0.0, 100.0)
    else:
        upper = 0.0
        for lower in (-0.25, -0.5, -1.0, -2.0, -4.0, -8.0, -16.0, -20.0):
            if discounted(lower) >= 0:
                bracket = (lower, upper)
                break
            upper = lower
        else:
            raise ValueError("No XIRR root in the negative-rate range")
    root = root_scalar(
        discounted,
        bracket=bracket,
        method="brentq",
    )
    return float(np.expm1(root.root))


def _xirr(
    fundings: pd.Series, monthly_krw: float, liquidation: tuple[pd.Timestamp, float]
) -> float:
    return _xirr_events(fundings, monthly_krw, [liquidation])


def run_dca(usd_returns: pd.Series, usdkrw: pd.Series, plan: DcaPlan) -> DcaResult:
    """Buy a total-return index at the first US close after each KST funding time.

    A quoted FX observation becomes eligible only `fx_quote_lag_sessions` US
    sessions later. The eligible rate proxies a broker exchange rate; it is not
    a historical executable quote. Fractional index units reinvest gross dividends.
    """
    nav = (1 + usd_returns).cumprod()
    closes = pd.DatetimeIndex(nav.index)
    fx = usdkrw.reindex(closes)
    months = pd.date_range(plan.first_month, closes[-1].date().isoformat(), freq="MS")
    fundings = [
        (day + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for day in months
    ]
    rows: list[dict[str, pd.Timestamp | float]] = []
    for funding in fundings:
        buy_pos = int(closes.searchsorted(funding, side="right"))
        if buy_pos == len(closes):
            continue
        quote_pos = int(closes.searchsorted(funding, side="right")) - 1 - plan.fx_quote_lag_sessions
        if quote_pos < 0:
            raise ValueError("No FX observation precedes funding with the requested quote lag")
        quote = float(fx.iloc[quote_pos])
        units = plan.monthly_krw / (quote * (1 + plan.fx_spread) * float(nav.iloc[buy_pos]))
        rows.append({
            "funding_at_kst": funding,
            "fx_reference_at_kst": closes[quote_pos],
            "fx_krw_per_usd": quote,
            "buy_at_kst": closes[buy_pos],
            "index_units": units,
        })
    ledger = pd.DataFrame(rows)
    paid = len(ledger) * plan.monthly_krw
    terminal = (float(ledger["index_units"].sum()) * float(nav.iloc[-1])
                * float(fx.iloc[-1]) * (1 - plan.fx_spread))

    xirr = _xirr(ledger["funding_at_kst"], plan.monthly_krw, (closes[-1], terminal))

    first_buy = ledger["buy_at_kst"].iloc[0]
    mark = fx / fx.shift(1)
    later = closes[closes > first_buy]
    daily_krw = ((1 + usd_returns) * mark - 1).loc[later]
    daily_usd = usd_returns.loc[later]
    elapsed = (closes[-1] - first_buy).total_seconds() / (86400 * 365.2425)
    krw_cagr, krw_vol, krw_mdd, krw_cvar = _asset_risk(daily_krw, elapsed)
    usd_cagr, usd_vol, usd_mdd, usd_cvar = _asset_risk(daily_usd, elapsed)
    return DcaResult(
        ledger=ledger,
        paid_krw=paid,
        terminal_krw=terminal,
        xirr=xirr,
        asset_cagr_krw=krw_cagr,
        asset_vol_krw=krw_vol,
        asset_mdd_krw=krw_mdd,
        asset_cvar95_krw=krw_cvar,
        asset_cagr_usd=usd_cagr,
        asset_vol_usd=usd_vol,
        asset_mdd_usd=usd_mdd,
        asset_cvar95_usd=usd_cvar,
    )
