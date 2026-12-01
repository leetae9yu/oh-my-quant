"""Collect all raw inputs into data/raw/*.parquet.

Usage: uv run python scripts/collect_data.py
Requires ~/.pgpass from scripts/wrds_login.py (a Duo push may be sent) and
BLS_CONTACT_EMAIL (sent to BLS in the User-Agent; kept out of the repository).
"""
import os
from datetime import date
from pathlib import Path

import yaml

from omq.data import sources
from omq.data.wrds_conn import connect

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

cfg = yaml.safe_load((ROOT / "configs" / "universe.yaml").read_text())
start = str(cfg["backtest"]["start"])
today = date.today().isoformat()
permnos = [p for asset in cfg["assets"].values() for p in asset["etfs"].values()]
RAW.mkdir(parents=True, exist_ok=True)

db = connect()
try:
    etf = sources.crsp_daily(db, permnos, start, today)
    etf.to_parquet(RAW / "crsp_etf_daily.parquet")
    print(f"crsp_etf_daily: {len(etf)} rows, {etf['date'].min().date()}..{etf['date'].max().date()}")

    payouts = sources.crsp_ordinary_distributions(db, permnos, start, today)
    payouts.to_parquet(RAW / "crsp_etf_distributions.parquet")
    print(f"crsp_etf_distributions: {len(payouts)} rows")

    fx = sources.compustat_fx(db, ["KRW", "USD"], start)
    fx.to_parquet(RAW / "fx_gbp_daily.parquet")
    print(f"fx_gbp_daily: {len(fx)} rows, {fx['date'].min().date()}..{fx['date'].max().date()}")
finally:
    db.close()

yields = sources.treasury_yields(range(int(start[:4]), date.today().year + 1))
yields.to_parquet(RAW / "treasury_yields.parquet")
print(f"treasury_yields: {len(yields)} rows, {yields['date'].min().date()}..{yields['date'].max().date()}")

cpi = sources.bls_cpi(os.environ["BLS_CONTACT_EMAIL"])
cpi.to_parquet(RAW / "bls_cpi_u.parquet")
print(f"bls_cpi_u: {len(cpi)} rows, {cpi['date'].min().date()}..{cpi['date'].max().date()}")

gold = sources.lbma_gold()
gold.to_parquet(RAW / "lbma_gold_pm.parquet")
print(f"lbma_gold_pm: {len(gold)} rows, {gold['date'].min().date()}..{gold['date'].max().date()}")
