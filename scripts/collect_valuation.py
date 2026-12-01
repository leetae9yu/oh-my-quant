"""Collect WRDS valuation inputs into data/raw/*.parquet (licensed data: never commit).

Usage: uv run python scripts/collect_valuation.py
Requires ~/.pgpass from scripts/wrds_login.py (a Duo push may be sent).
Files that already exist are skipped; delete one to refresh it.
- S&P 500 (gvkeyx 000003): index-level EPS/dividends/book value from comp.idx_mth.
- Nasdaq 100 (gvkeyx 000208): no index-level EPS in Compustat, so keep its constituent
  history and every past member's WRDS Financial Ratios rows to aggregate later.
- FRB H.15 monthly T-bill, 10-year and Baa yields.
"""
from pathlib import Path

from omq.data import sources
from omq.data.wrds_conn import connect

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPX, NDX = "000003", "000208"
INDEX_START = "1962-01-01"
RATIO_START = "1995-01-01"  # Nasdaq 100 constituent history starts 1995-01-01

RAW.mkdir(parents=True, exist_ok=True)
db = connect()
try:
    if not (RAW / "comp_index_monthly.parquet").exists():
        idx = sources.compustat_index_monthly(db, [SPX, NDX], INDEX_START)
        idx.to_parquet(RAW / "comp_index_monthly.parquet")
        print(f"comp_index_monthly: {len(idx)} rows")

    if (RAW / "ndx_members.parquet").exists():
        members = None
    else:
        members = sources.compustat_index_members(db, NDX)
        members.to_parquet(RAW / "ndx_members.parquet")
        print(f"ndx_members: {len(members)} spells, {members['gvkey'].nunique()} firms")

    if not (RAW / "ndx_member_ratios.parquet").exists():
        import pandas as pd

        members = members if members is not None else pd.read_parquet(RAW / "ndx_members.parquet")
        ratios = sources.firm_valuation_ratios(db, members["gvkey"].unique(), RATIO_START)
        ratios.to_parquet(RAW / "ndx_member_ratios.parquet")
        print(f"ndx_member_ratios: {len(ratios)} rows")

    if not (RAW / "frb_rates_monthly.parquet").exists():
        rates = sources.frb_monthly_rates(db, INDEX_START)
        rates.to_parquet(RAW / "frb_rates_monthly.parquet")
        print(f"frb_rates_monthly: {len(rates)} rows, {rates['date'].min().date()}..{rates['date'].max().date()}")
finally:
    db.close()
