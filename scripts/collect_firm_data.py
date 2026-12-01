"""Collect firm-level WRDS inputs for point-in-time valuation (licensed data: never commit).

Usage: uv run python scripts/collect_firm_data.py
Requires ~/.pgpass from scripts/wrds_login.py (a Duo push may be sent).
Writes one parquet per calendar year and skips files that already exist, so a rerun
only downloads what is missing. Delete a file to refresh it.
"""
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd
import wrds

from omq.data import sources
from omq.data.wrds_conn import connect

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIRST_YEAR = 1962
LAST_YEAR = date.today().year


def collect_years(
    db: wrds.Connection, name: str, fetch: Callable[[wrds.Connection, int], pd.DataFrame],
) -> None:
    folder = RAW / name
    folder.mkdir(parents=True, exist_ok=True)
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        path = folder / f"{year}.parquet"
        if path.exists():
            continue
        df = fetch(db, year)
        if df.empty:
            print(f"{name} {year}: no rows")
            continue
        df.to_parquet(path)
        print(f"{name} {year}: {len(df)} rows")


db = connect()
try:
    links_path = RAW / "ccm_links.parquet"
    if not links_path.exists():
        links = sources.ccm_links(db)
        links.to_parquet(links_path)
        print(f"ccm_links: {len(links)} rows, {links['gvkey'].nunique()} gvkeys")
    collect_years(db, "crsp_msf", sources.crsp_monthly_equities)
    collect_years(db, "comp_fundq", sources.compustat_quarterly)
finally:
    db.close()
