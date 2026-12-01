"""Build data/processed/*.parquet from data/raw and print a proxy-vs-ETF validation report.

Usage: uv run python scripts/build_panel.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from omq.data.panel import build

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"

cfg = yaml.safe_load((ROOT / "configs" / "universe.yaml").read_text())
tables = build(ROOT / "data" / "raw", cfg)
OUT.mkdir(parents=True, exist_ok=True)
for name, df in tables.items():
    df.to_parquet(OUT / f"{name}.parquet")

usd, krw, src, prox = (tables[k] for k in ("returns_usd", "returns_krw", "sources", "proxies_usd"))
print(f"panel: {pd.Timestamp(usd.index.min()).date()}..{pd.Timestamp(usd.index.max()).date()}, {len(usd)} days")
print("NaN per sleeve (USD):", usd.isna().sum().to_dict(), " (KRW):", krw.isna().sum().to_dict())

print("\nsource segments:")
for sleeve in src.columns:
    labels = src[sleeve].astype(object)
    seg = (labels != labels.shift()).cumsum()
    for _, block in labels.groupby(seg):
        first, last = pd.Timestamp(block.index[0]).date(), pd.Timestamp(block.index[-1]).date()
        print(f"  {sleeve:5s} {block.iloc[0]!s:24s} {first}..{last} ({len(block)}d)")


def monthly(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(pd.DatetimeIndex(r.index).tz_localize(None).to_period("M")).prod() - 1


print("\nproxy vs ETF on overlapping days:")
for sleeve in prox.columns:
    proxy_name = cfg["assets"][sleeve]["proxy"]
    is_etf = src[sleeve] != proxy_name
    both = pd.DataFrame({"etf": usd[sleeve].where(is_etf), "proxy": prox[sleeve]}).dropna()
    etf_r, proxy_r = both.loc[:, "etf"], both.loc[:, "proxy"]
    m = pd.DataFrame({"etf": monthly(etf_r), "proxy": monthly(proxy_r)})
    yrs = len(both) / 252
    ann = (1 + both).prod() ** (1 / yrs) - 1
    beta = np.polyfit(m["proxy"], m["etf"], 1)[0]
    te = (m["etf"] - m["proxy"]).std() * np.sqrt(12)
    span = pd.DatetimeIndex(both.index)
    print(
        f"  {sleeve:5s} {span.min():%Y-%m-%d}..{span.max():%Y-%m-%d} "
        f"corr d={both.corr().iloc[0, 1]:.3f} m={m.corr().iloc[0, 1]:.3f} "
        f"ann etf={ann['etf']:.2%} proxy={ann['proxy']:.2%} TE={te:.2%} beta(etf~proxy)={beta:.2f}"
    )

fx = tables["usdkrw"]["usdkrw"]
checks = pd.DatetimeIndex(["1999-04-05", "2008-11-24", "2020-03-19", "2025-12-31"])
fx_by_session = pd.Series(fx.to_numpy(), index=tables["sessions"]["us_session"])
print("\nUSDKRW spot checks (US session):", fx_by_session.reindex(checks, method="ffill").round(1).to_dict())
flat = pd.Series(usd.abs().to_numpy().ravel(), index=pd.MultiIndex.from_product([usd.index, usd.columns]))
print("largest |daily USD return|:", flat.nlargest(5).round(4).to_dict())
