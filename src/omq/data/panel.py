"""Turn data/raw inputs into one daily total-return panel per sleeve, in USD and KRW.

Proxy formulas (used only before a sleeve's ETF has returns):
- CASH: 3M T-bill yield accrued over calendar days since the previous trading day.
- LTT:  20Y par bond repriced at the new yield: P = c/y (1 - (1+y/2)^-40) + (1+y/2)^-40,
        with c = yesterday's yield; return = P - 1 + c * dt.
- GOLD: LBMA PM USD fix, forward-filled onto US trading days.
Each proxy has the sleeve's ETF expense ratio deducted pro rata.
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LTT_MATURITY_YEARS = 20


def trading_days(etf: pd.DataFrame, anchor_permno: int, start: str) -> pd.DatetimeIndex:
    days = etf.loc[etf["permno"] == anchor_permno, "date"]
    return pd.DatetimeIndex(days[days >= start].sort_values().unique(), name="date")


def kst_closes(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    close = days.tz_localize("America/New_York") + pd.Timedelta(hours=16)
    return close.tz_convert("Asia/Seoul").rename("observed_at_kst")


def etf_returns(etf: pd.DataFrame, permno: int, days: pd.DatetimeIndex) -> pd.Series:
    s = etf.loc[etf["permno"] == permno].set_index("date")["ret"]
    return s.reindex(days)


def _calendar_dt(days: pd.DatetimeIndex) -> pd.Series:
    gap = pd.Series(days, index=days).diff().dt.days
    return gap / 365.0


def _dated(df: pd.DataFrame, col: str) -> pd.Series:
    s = pd.Series(df[col].to_numpy(dtype=float), index=pd.DatetimeIndex(df["date"]))
    return s.dropna()


def _on_days(series: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    union = series.index.union(days)
    return series.reindex(union).ffill().reindex(days)


def cash_proxy(yields: pd.DataFrame, days: pd.DatetimeIndex, fee: float) -> pd.Series:
    y = _on_days(_dated(yields, "3 Mo") / 100, days)
    dt = _calendar_dt(days)
    return (y.shift(1) - fee) * dt


def ltt_proxy(yields: pd.DataFrame, days: pd.DatetimeIndex, fee: float) -> pd.Series:
    y = _on_days(_dated(yields, "20 Yr") / 100, days)
    c = y.shift(1)
    disc = (1 + y / 2) ** (-2 * LTT_MATURITY_YEARS)
    price = c / y * (1 - disc) + disc
    dt = _calendar_dt(days)
    return price - 1 + (c - fee) * dt


def gold_proxy(gold: pd.DataFrame, days: pd.DatetimeIndex, fee: float) -> pd.Series:
    p = _on_days(_dated(gold, "usd"), days)
    return p.pct_change() - fee * _calendar_dt(days)


def usdkrw(fx: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    actual = fx.loc[fx["exrattpd"] == "AR"]
    krw = _dated(actual.loc[actual["tocurd"] == "KRW"], "exratd")
    usd = _dated(actual.loc[actual["tocurd"] == "USD"], "exratd")
    rate = (krw / usd).dropna()
    return _on_days(rate, days).rename("usdkrw")


def splice(candidates: list[tuple[str, pd.Series]]) -> tuple[pd.Series, pd.Series]:
    """First non-NaN return per day in priority order; also returns which source was used."""
    ret = pd.Series(np.nan, index=candidates[0][1].index)
    src = pd.Series(pd.NA, index=ret.index, dtype="string")
    for name, series in candidates:
        fill = ret.isna() & series.notna()
        ret[fill] = series[fill]
        src[fill] = name
    return ret, src


def build(raw: Path, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    etf = pd.read_parquet(raw / "crsp_etf_daily.parquet")
    yields = pd.read_parquet(raw / "treasury_yields.parquet")
    gold = pd.read_parquet(raw / "lbma_gold_pm.parquet")
    fx = pd.read_parquet(raw / "fx_gbp_daily.parquet")

    assets = cfg["assets"]
    days = trading_days(etf, assets["SPX"]["etfs"]["SPY"], str(cfg["backtest"]["start"]))
    proxies = {
        "treasury_3m_accrual": lambda fee: cash_proxy(yields, days, fee),
        "treasury_20y_synthetic": lambda fee: ltt_proxy(yields, days, fee),
        "lbma_gold_pm": lambda fee: gold_proxy(gold, days, fee),
    }

    rets, srcs, proxy_series = {}, {}, {}
    for sleeve, spec in assets.items():
        candidates = [(tic, etf_returns(etf, p, days)) for tic, p in spec["etfs"].items()]
        if spec["proxy"]:
            proxy = proxies[spec["proxy"]](spec["proxy_fee"])
            proxy_series[sleeve] = proxy
            candidates.append((spec["proxy"], proxy))
        rets[sleeve], srcs[sleeve] = splice(candidates)

    usd = pd.DataFrame(rets).iloc[1:]
    fxs = usdkrw(fx, days)
    fx_ret = (fxs / fxs.shift(1) - 1).reindex(usd.index)
    krw = (1 + usd).mul(1 + fx_ret, axis=0) - 1
    result = {
        "returns_usd": usd,
        "returns_krw": krw,
        "usdkrw": fxs.reindex(usd.index).to_frame(),
        "sources": pd.DataFrame(srcs).iloc[1:],
        "proxies_usd": pd.DataFrame(proxy_series).iloc[1:],
    }
    result["sessions"] = pd.DataFrame(
        {"us_session": usd.index}, index=kst_closes(pd.DatetimeIndex(usd.index))
    )
    for table in result.values():
        if table is not result["sessions"]:
            table.index = kst_closes(pd.DatetimeIndex(table.index))
    return result
