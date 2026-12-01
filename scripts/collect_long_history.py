"""Collect 1973-2025 daily aggregates for a long-history regime detector.

Usage: uv run python -m scripts.collect_long_history
Writes data/raw/long_history.parquet (gitignored; derived from licensed WRDS
data): per US session, the cap-weighted total return of all CRSP ordinary
common shares, of Nasdaq-listed ones, the count of shares, plus FRB 3M bill
and 10Y/20Y Treasury yields. Weights use the previous session's market cap,
so a return never uses its own day's price. No row-level security data is
stored.
"""

from pathlib import Path

import pandas as pd

from omq.data.wrds_conn import connect, query

ROOT = Path(__file__).resolve().parents[1]
SQL = """
WITH base AS (
    SELECT s.dlycaldt AS day, s.permno, s.primaryexch, s.dlyret,
           lag(s.dlycap) OVER (PARTITION BY s.permno ORDER BY s.dlycaldt) AS prior_cap
    FROM crsp.dsf_v2 s
    JOIN crsp.stksecurityinfohist h
      ON h.permno = s.permno AND s.dlycaldt BETWEEN h.secinfostartdt AND h.secinfoenddt
    WHERE s.dlycaldt BETWEEN date '{first}' AND date '{last}'
      AND h.issuertype = 'CORP' AND h.securitytype = 'EQTY' AND h.sharetype = 'NS'
)
SELECT day,
       sum(prior_cap * dlyret) / sum(prior_cap) AS market_ret,
       sum(CASE WHEN primaryexch = 'Q' THEN prior_cap * dlyret END)
         / nullif(sum(CASE WHEN primaryexch = 'Q' THEN prior_cap END), 0) AS nasdaq_ret,
       count(*) AS shares,
       count(*) FILTER (WHERE primaryexch = 'Q') AS nasdaq_shares
FROM base
WHERE prior_cap > 0 AND dlyret IS NOT NULL AND dlyret > -1
GROUP BY day ORDER BY day
"""
RATES = """
SELECT date AS day, dtb3, dgs10, dgs20 FROM frb.rates_daily
WHERE date BETWEEN date '1972-01-01' AND date '2025-12-31' ORDER BY date
"""


def main() -> None:
    frames = []
    with connect() as db:
        # Year-sized chunks keep each server-side window aggregate small.
        for year in range(1972, 2026):
            frames.append(query(db, SQL.format(first=f"{year - 1}-12-15", last=f"{year}-12-31")))
            print(f"collected {year}", flush=True)
        rates = query(db, RATES)
    equity = pd.concat(frames, ignore_index=True)
    equity["day"] = pd.to_datetime(equity["day"])
    equity = equity.loc[equity["day"] >= pd.Timestamp("1973-01-01")].drop_duplicates("day", keep="last")
    rates["day"] = pd.to_datetime(rates["day"])
    table = equity.merge(rates, on="day", how="left").sort_values("day")
    out = ROOT / "data/raw/long_history.parquet"
    table.to_parquet(out, index=False)
    print(f"wrote {out} rows={len(table)} first={table['day'].min():%Y-%m-%d} last={table['day'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
