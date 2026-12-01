"""Run monthly SPY-only and QQQ-only KRW DCA and FX-timing sensitivities.

Usage: uv run python scripts/run_dca_baselines.py
"""
from pathlib import Path

import pandas as pd

from omq.engine.dca import DcaPlan, run_dca

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "baseline"
AUDIT = ROOT / "data" / "processed" / "baselines"
OUT.mkdir(parents=True, exist_ok=True)
AUDIT.mkdir(parents=True, exist_ok=True)

usd = pd.read_parquet(ROOT / "data/processed/returns_usd.parquet")
fx = pd.read_parquet(ROOT / "data/processed/usdkrw.parquet")["usdkrw"]

rows = []
for period, first_month in (("1999-2025", "1999-05-01"), ("2007-2025", "2007-06-01")):
    for ticker, sleeve in (("SPY", "SPX"), ("QQQ", "NDX")):
        for lag in (0, 1, 2):
            for spread in (0.0, 0.001, 0.0025):
                result = run_dca(
                    usd[sleeve], fx,
                    DcaPlan(first_month, fx_spread=spread, fx_quote_lag_sessions=lag),
                )
                if lag == 1 and spread == 0:
                    result.ledger.to_parquet(AUDIT / f"{period}_{ticker}_trades.parquet")
                rows.append({
                    "period": period,
                    "ticker": ticker,
                    "fx_quote_lag_sessions": lag,
                    "fx_spread_each_way": spread,
                    "contributions": len(result.ledger),
                    "first_funding_kst": result.ledger["funding_at_kst"].iloc[0],
                    "last_valuation_kst": usd.index[-1],
                    "paid_krw": result.paid_krw,
                    "terminal_krw": result.terminal_krw,
                    "profit_krw": result.terminal_krw - result.paid_krw,
                    "xirr": result.xirr,
                    "asset_twr_cagr_krw": result.asset_cagr_krw,
                    "asset_vol_krw": result.asset_vol_krw,
                    "asset_mdd_krw": result.asset_mdd_krw,
                    "asset_cvar95_krw": result.asset_cvar95_krw,
                    "asset_twr_cagr_usd": result.asset_cagr_usd,
                    "asset_vol_usd": result.asset_vol_usd,
                    "asset_mdd_usd": result.asset_mdd_usd,
                    "asset_cvar95_usd": result.asset_cvar95_usd,
                })

table = pd.DataFrame(rows)
table.to_csv(OUT / "baseline_summary.csv", index=False, encoding="utf-8-sig")
main = table[(table.fx_quote_lag_sessions == 1) & (table.fx_spread_each_way == 0)]
print(main.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nSensitivity (XIRR min/max by period and ticker):")
print(table.groupby(["period", "ticker"])["xirr"].agg(["min", "max"]).to_string())
print("\nOutput:", OUT / "baseline_summary.csv")
