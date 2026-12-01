"""Build point-in-time valuation panels into data/processed/valuation/ (licensed: never commit).

Usage: uv run python scripts/build_valuation.py
Inputs come from collect_valuation.py, collect_firm_data.py and collect_data.py (CPI).
"""
from pathlib import Path

import pandas as pd

from omq.data.valuation import (
    aggregate_valuation,
    firm_market_caps,
    firm_valuation_panel,
    index_valuation,
    members_at,
    quarterly_fundamentals,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "valuation"
MSF_COLS = ["permno", "date", "mthcap", "primaryexch", "usincflg", "sharetype", "securitysubtype"]
FUNDQ_COLS = ["gvkey", "datadate", "fyearq", "rdq", "curcdq", "ibq", "saleq", "oibdpq", "ceqq"]
TOP_N = 500

OUT.mkdir(parents=True, exist_ok=True)
msf = pd.concat(pd.read_parquet(p, columns=MSF_COLS) for p in sorted((RAW / "crsp_msf").glob("*.parquet")))
fundq = pd.concat(pd.read_parquet(p, columns=FUNDQ_COLS) for p in sorted((RAW / "comp_fundq").glob("*.parquet")))
links = pd.read_parquet(RAW / "ccm_links.parquet")

caps = firm_market_caps(msf, links)
del msf
quarters = quarterly_fundamentals(fundq)
del fundq
panel = firm_valuation_panel(caps, quarters)
panel.to_parquet(OUT / "firm_month.parquet")
print(f"firm_month: {len(panel)} rows, {panel['gvkey'].nunique()} firms, "
      f"{panel['date'].min().date()}..{panel['date'].max().date()}")

panel["cap_rank"] = panel.groupby("date")["mktcap"].rank(ascending=False, method="first")
ndx = members_at(panel, pd.read_parquet(RAW / "ndx_members.parquet"))
universes = {
    "us_all": panel,
    "us_top500": panel.loc[panel["cap_rank"] <= TOP_N],
    "nasdaq_all": panel.loc[panel["nasdaq"]],
    "ndx_members": panel.loc[ndx],
}
aggregate = pd.concat([aggregate_valuation(df, name) for name, df in universes.items()], ignore_index=True)
aggregate.to_parquet(OUT / "aggregate_month.parquet")
for name, g in aggregate.groupby("universe"):
    recent = g.loc[g["date"] >= "2000-01-01"]
    print(f"{name:12s} {g['date'].min().date()}..{g['date'].max().date()} "
          f"median ep_coverage since 2000 {recent['ep_coverage'].median():.3f}")

index = pd.read_parquet(RAW / "comp_index_monthly.parquet")
spx = index_valuation(index.loc[index["gvkeyx"] == "000003"], pd.read_parquet(RAW / "bls_cpi_u.parquet"))
spx.to_parquet(OUT / "spx_index_month.parquet")
print(f"spx_index_month: {len(spx)} rows, CAPE from {spx.loc[spx['cape'].notna(), 'date'].min().date()}")
