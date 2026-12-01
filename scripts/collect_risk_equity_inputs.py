"""Collect cached WRDS year aggregates for the E1-E3 equity-risk panel.

Usage:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c 1 prlimit --as=3221225472 -- \
uv run python scripts/collect_risk_equity_inputs.py

The daily query aggregates on WRDS. No daily row-level extract is downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

import polars as pl
import wrds

from omq.data.wrds_conn import connect, query

ROOT: Final = Path(__file__).resolve().parents[1]
RAW: Final = ROOT / "data" / "raw" / "risk_equity_inputs"
FIRST_YEAR: Final = 1962
LAST_YEAR: Final = 2025

MONTHLY_STATUS_SQL: Final = """
SELECT
    permno::bigint AS permno,
    mthcaldt AS signal_month,
    mthretflg AS signal_return_flag,
    conditionaltype AS signal_conditional_type,
    tradingstatusflg AS signal_trading_status
FROM crsp.msf_v2
WHERE securitytype = 'EQTY'
  AND mthcaldt BETWEEN DATE '{year}-01-01' AND DATE '{year}-12-31'
ORDER BY mthcaldt, permno
"""

DAILY_RISK_SQL: Final = """
SELECT
    permno::bigint AS permno,
    (date_trunc('month', dlycaldt) + INTERVAL '1 month - 1 day')::date
        AS signal_month,
    sum(power(least(dlyret::double precision, 0.0), 2))
        FILTER (WHERE dlyret IS NOT NULL)
        AS liquidity_downside_second_moment,
    sum(power(abs(least(dlyret::double precision, 0.0)), 3))
        FILTER (WHERE dlyret IS NOT NULL)
        AS liquidity_downside_third_abs_moment,
    sum(power(least(dlyret::double precision, 0.0), 4))
        FILTER (WHERE dlyret IS NOT NULL)
        AS liquidity_downside_fourth_moment,
    max(dlyret::double precision)
        AS liquidity_max_daily_return,
    avg(abs(dlyret::double precision))
        AS liquidity_mean_abs_return,
    avg(abs(dlyprc::double precision) * dlyvol::double precision)
        FILTER (WHERE dlyprc IS NOT NULL AND dlyvol IS NOT NULL)
        AS liquidity_mean_dollar_volume,
    avg(CASE WHEN dlyvol = 0 THEN 1.0 ELSE 0.0 END)
        FILTER (WHERE dlyvol IS NOT NULL)
        AS liquidity_zero_volume_share,
    avg(dlyvol::double precision)
        AS liquidity_mean_volume,
    avg(abs(dlyprc::double precision))
        AS liquidity_mean_abs_price,
    avg(
        CASE
            WHEN dlyask > 0 AND dlybid > 0 AND dlyask >= dlybid
            THEN (dlyask - dlybid)::double precision
                 / nullif((dlyask + dlybid)::double precision / 2.0, 0.0)
        END
    ) AS liquidity_mean_relative_spread,
    count(*)::bigint AS liquidity_daily_observations
FROM crsp.dsf_v2
WHERE dlycaldt BETWEEN DATE '{year}-01-01' AND DATE '{year}-12-31'
  AND securitytype = 'EQTY'
  AND sharetype = 'NS'
  AND securitysubtype = 'COM'
  AND usincflg = 'Y'
  AND issuertype IN ('ACOR', 'CORP')
  AND primaryexch IN ('N', 'A', 'Q')
  AND conditionaltype = 'RW'
  AND tradingstatusflg = 'A'
GROUP BY permno, date_trunc('month', dlycaldt)
ORDER BY signal_month, permno
"""

VINTAGE_PROBE_SQL: Final = """
SELECT table_schema, table_name
FROM information_schema.tables
WHERE lower(table_schema) LIKE '%comp%'
  AND (
      lower(table_name) LIKE '%point%time%'
      OR lower(table_name) LIKE '%vintage%'
      OR lower(table_name) LIKE '%snapshot%'
  )
ORDER BY table_schema, table_name
"""


class HashEntry(TypedDict):
    """One immutable raw-cache fingerprint."""

    sha256: str
    bytes: int
    rows: int
    query_sha256: str | None


class VintageProbe(TypedDict):
    """Cheap entitlement metadata probe result."""

    candidate_tables: list[str]
    strict_pit_available: bool
    conclusion: str


@dataclass(frozen=True, slots=True)
class Collection:
    """One server-side query and its year-cache directory."""

    name: str
    sql: str


def file_sha256(path: Path) -> str:
    """Hash a cache file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def persist_year(
    db: wrds.Connection,
    collection: Collection,
    year: int,
) -> HashEntry:
    """Fetch and atomically persist one bounded annual aggregate."""
    folder = RAW / collection.name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{year}.parquet"
    source_path = path.with_suffix(".source.json")
    sql = collection.sql.format(year=year)
    if path.exists():
        rows = int(pl.scan_parquet(path).select(pl.len()).collect().item())
        source = json.loads(source_path.read_text()) if source_path.exists() else {}
        return {
            "sha256": file_sha256(path), "bytes": path.stat().st_size,
            "rows": rows, "query_sha256": source.get("query_sha256"),
        }

    pandas_frame = query(db, sql)
    frame = pl.from_pandas(pandas_frame, include_index=False)
    temporary = path.with_suffix(".parquet.tmp")
    frame.write_parquet(temporary, compression="zstd", statistics=True)
    temporary.replace(path)
    query_hash = hashlib.sha256(sql.encode()).hexdigest()
    source_path.write_text(json.dumps({"query_sha256": query_hash}) + "\n")
    print(f"{collection.name} {year}: {frame.height} rows", flush=True)
    return {
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "rows": frame.height,
        "query_sha256": query_hash,
    }


def parse_args() -> argparse.Namespace:
    """Parse an optional bounded year range for recovery reruns."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-year", type=int, default=FIRST_YEAR)
    parser.add_argument("--last-year", type=int, default=LAST_YEAR)
    return parser.parse_args()


def main() -> None:
    """Collect status flags, daily aggregates, entitlement metadata, and hashes."""
    args = parse_args()
    if not FIRST_YEAR <= args.first_year <= args.last_year <= LAST_YEAR:
        raise ValueError("year range must be within 1962..2025")  # noqa: GENERIC_ERR_OK
    RAW.mkdir(parents=True, exist_ok=True)
    collections = (
        Collection("monthly_status", MONTHLY_STATUS_SQL),
        Collection("daily_risk", DAILY_RISK_SQL),
    )
    hashes: dict[str, HashEntry] = {}
    with connect() as db:
        candidates = query(db, VINTAGE_PROBE_SQL)
        names = [
            f"{schema}.{table}"
            for schema, table in candidates.itertuples(index=False, name=None)
        ]
        for collection in collections:
            for year in range(args.first_year, args.last_year + 1):
                relative = f"{collection.name}/{year}.parquet"
                hashes[relative] = persist_year(db, collection, year)

    probe: VintageProbe = {
        "candidate_tables": names,
        "strict_pit_available": bool(names),
        "conclusion": (
            "No metadata-visible genuine PIT-vintage Compustat product; use current "
            "vintage with strict announcement lag."
            if not names
            else "Candidate tables require product-level validation before strict PIT use."
        ),
    }
    (RAW / "vintage_probe.json").write_text(
        json.dumps(probe, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (RAW / "hashes.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"collection complete: {len(hashes)} year files; "
        f"strict_pit_available={probe['strict_pit_available']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
