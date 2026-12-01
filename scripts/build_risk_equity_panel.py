"""Build the canonical E1-E3 panel and aggregated public audit.

Usage:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c 1 prlimit --as=3221225472 -- \
uv run python scripts/build_risk_equity_panel.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Final

import duckdb

from omq.data.risk_equity_panel import (
    BASE_FEATURES,
    BEHAVIOR_FEATURES,
    FUND_FEATURES,
    LIQUIDITY_FEATURES,
    PanelSources,
    build_panel_year,
    configure_duckdb,
    feature_manifest,
    register_sources,
    write_feature_manifest,
)
from omq.data.risk_equity_sql import FIRST_SIGNAL_YEAR, LAST_SIGNAL_YEAR

ROOT: Final = Path(__file__).resolve().parents[1]
RAW: Final = ROOT / "data" / "raw"
OUT: Final = ROOT / "data" / "processed" / "risk_lab" / "equity_panel"
FEATURES: Final = (
    *BASE_FEATURES,
    *BEHAVIOR_FEATURES,
    *FUND_FEATURES,
    *LIQUIDITY_FEATURES,
)


class MissingAuditError(RuntimeError):
    """Raised when DuckDB fails to return a yearly aggregate."""


def file_sha256(path: Path) -> str:
    """Hash one generated year without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    """Parse a bounded signal-year range for resumable builds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-year", type=int, default=FIRST_SIGNAL_YEAR)
    parser.add_argument("--last-year", type=int, default=LAST_SIGNAL_YEAR)
    parser.add_argument("--rebuild", action="store_true")
    return parser.parse_args()


def audit_year(
    connection: duckdb.DuckDBPyConnection,
    year: int,
    path: Path,
) -> dict[str, int | float | str]:
    """Compute only aggregated, publishable coverage statistics."""
    feature_counts = ", ".join(
        f'count("{column}")::BIGINT AS "{column}_observed"' for column in FEATURES
    )
    columns = [
        "signal_year",
        "rows",
        "permnos",
        "target_observed",
        "target_missing",
        "target_return_minus_one",
        "gvkey_observed",
        "duplicate_share_classes",
        *(f"{column}_observed" for column in FEATURES),
    ]
    values = connection.execute(
        f"""
        SELECT
            {year}::BIGINT,
            count(*)::BIGINT,
            count(DISTINCT permno)::BIGINT,
            count(target_return)::BIGINT,
            count(*) FILTER (WHERE target_return IS NULL)::BIGINT,
            count(*) FILTER (WHERE target_return = -1.0)::BIGINT,
            count(gvkey)::BIGINT,
            count(*) FILTER (WHERE fund_duplicate_share_class)::BIGINT,
            {feature_counts}
        FROM read_parquet('{path.as_posix()}')
        """
    ).fetchone()
    if values is None:
        raise MissingAuditError(f"No aggregate returned for {path}")
    return dict(zip(columns, values, strict=True))


def main() -> None:
    """Execute the bounded annual build and write public aggregate audits."""
    args = parse_args()
    if not FIRST_SIGNAL_YEAR <= args.first_year <= args.last_year <= LAST_SIGNAL_YEAR:
        raise ValueError("year range must be within 1990..2025")  # noqa: GENERIC_ERR_OK

    required = set(range(args.first_year, args.last_year + 1))
    for collection in ("monthly_status", "daily_risk"):
        available = {
            int(path.stem)
            for path in (RAW / "risk_equity_inputs" / collection).glob("*.parquet")
        }
        missing = required - available
        if missing:
            raise MissingAuditError(f"{collection}: missing required signal years {sorted(missing)}")
    OUT.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    configure_duckdb(connection, OUT / ".duckdb_tmp")
    register_sources(
        connection,
        PanelSources(
            monthly_glob=RAW / "crsp_msf" / "*.parquet",
            monthly_status_glob=RAW / "risk_equity_inputs" / "monthly_status" / "*.parquet",
            daily_risk_glob=RAW / "risk_equity_inputs" / "daily_risk" / "*.parquet",
            fundq_glob=RAW / "comp_fundq" / "*.parquet",
            links_file=RAW / "ccm_links.parquet",
        ),
    )

    rows: list[dict[str, int | float | str]] = []
    hashes: dict[str, str] = {}
    for year in range(args.first_year, args.last_year + 1):
        path = OUT / f"{year}.parquet"
        if args.rebuild or not path.exists():
            build_panel_year(connection, year, path)
        audit = audit_year(connection, year, path)
        rows.append(audit)
        hashes[path.name] = file_sha256(path)
        print(
            f"panel {year}: rows={audit['rows']} "
            f"target_missing={audit['target_missing']}",
            flush=True,
        )

    write_feature_manifest(OUT / "feature_groups.json")
    write_feature_manifest(OUT.parent / "equity_feature_groups.json")
    audit_path = OUT / "data_audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    first_panel = OUT / f"{args.first_year}.parquet"
    schema = [
        {"name": name, "type": data_type, "nullable": nullable == "YES"}
        for name, data_type, nullable, *_ in connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{first_panel.as_posix()}')"
        ).fetchall()
    ]
    status_years = {
        int(path.stem)
        for path in (RAW / "risk_equity_inputs" / "monthly_status").glob("*.parquet")
    }
    daily_years = {
        int(path.stem)
        for path in (RAW / "risk_equity_inputs" / "daily_risk").glob("*.parquet")
    }
    audit_json = {
        "panel_contract": feature_manifest(),
        "schema": schema,
        "panel_sha256": hashes,
        "aggregate_by_year": rows,
        "source_and_vintage_gaps": {
            "missing_monthly_status_years": sorted(
                set(range(1962, 2026)) - status_years
            ),
            "missing_daily_risk_years": sorted(set(range(1962, 2026)) - daily_years),
            "missing_required_daily_risk_years": sorted(required - daily_years),
            "compustat_vintage": (
                "Current vintage; announcement-delay handled, restatement look-ahead "
                "remains possible."
            ),
            "strict_point_in_time": False,
            "daily_source": (
                "Server-side monthly aggregates from CRSP dsf_v2; no daily row-level "
                "download."
            ),
        },
    }
    (OUT / "data_audit.json").write_text(
        json.dumps(audit_json, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    connection.close()
    print(
        f"build complete: years={len(rows)} rows={sum(int(row['rows']) for row in rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
