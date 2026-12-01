"""Collect the fixed adaptive-model ETF data without changing prior inputs.

Run: taskset -c 0 uv run python -m scripts.collect_adaptive_market
Licensed prices, distributions and corporate actions remain under data/raw.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, override

import polars as pl

from omq.data.sources import crsp_ordinary_distributions
from omq.data.wrds_conn import connect, query

ROOT: Final = Path(__file__).resolve().parents[1]
RAW: Final = ROOT / "data/raw/adaptive_market"
TICKERS: Final = (
    "SPY", "QQQ", "GLD", "BIL", "TLT", "IEF", "IWM", "EFA",
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
    "QLD", "EEM", "TIP", "LQD", "HYG", "IAU",
)
FILES: Final = ("daily.parquet", "distributions.parquet", "actions.parquet", "names.parquet", "symbols.json")


@dataclass(frozen=True, slots=True)
class SecurityIdentityError(Exception):
    ticker: str
    candidates: tuple[int, ...]

    @override
    def __str__(self) -> str:
        return f"ETF {self.ticker} has ambiguous current PERMNOs: {self.candidates}"


def main() -> None:
    if all((RAW / name).exists() for name in FILES):
        print("ADAPTIVE MARKET DATA ALREADY COLLECTED", flush=True)
        return
    RAW.mkdir(parents=True, exist_ok=True)
    tickers_sql = ",".join(f"'{ticker}'" for ticker in TICKERS)
    with connect() as db:
        names = pl.from_pandas(query(db, f"""
            SELECT permno, ticker, securitynm AS comnam,
                   secinfostartdt AS namedt, secinfoenddt AS nameenddt,
                   securitytype, securitysubtype, issuertype
            FROM crsp.stksecurityinfohist
            WHERE ticker IN ({tickers_sql})
            ORDER BY ticker, namedt
        """))
        symbols: dict[str, int] = {}
        for ticker in TICKERS:
            candidates = names.filter(
                (pl.col("ticker") == ticker)
                & (pl.col("nameenddt").cast(pl.Date) >= pl.date(2025, 1, 1))
            ).get_column("permno").unique().sort().to_list()
            ids = tuple(int(value) for value in candidates)
            if len(ids) != 1:
                raise SecurityIdentityError(ticker, ids)
            symbols[ticker] = ids[0]
        ids_sql = ",".join(str(value) for value in symbols.values())
        daily = pl.from_pandas(query(db, f"""
            SELECT permno, dlycaldt AS date, ticker, dlyret AS ret,
                   dlyretx AS retx, dlyprc AS prc, dlyorddivamt AS div,
                   dlyvol AS volume
            FROM crsp.dsf_v2
            WHERE permno IN ({ids_sql})
              AND dlycaldt BETWEEN DATE '1990-01-01' AND DATE '2025-12-31'
            ORDER BY permno, dlycaldt
        """)).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("ret", "retx", "prc", "div", "volume").cast(pl.Float64),
        )
        distributions = pl.from_pandas(crsp_ordinary_distributions(
            db, symbols.values(), "1990-01-01", "2025-12-31",
        ))
        actions = pl.from_pandas(query(db, f"""
            SELECT *
            FROM crsp.stkdistributions
            WHERE permno IN ({ids_sql})
              AND disexdt BETWEEN DATE '1990-01-01' AND DATE '2025-12-31'
            ORDER BY permno, disexdt
        """))
    names.write_parquet(RAW / "names.parquet")
    daily.write_parquet(RAW / "daily.parquet")
    distributions.write_parquet(RAW / "distributions.parquet")
    actions.write_parquet(RAW / "actions.parquet")
    _ = (RAW / "symbols.json").write_text(json.dumps(symbols, indent=2, sort_keys=True) + "\n")
    print(
        f"ADAPTIVE MARKET DATA COMPLETE assets={len(symbols)} "
        f"daily_rows={daily.height} distributions={distributions.height} actions={actions.height}",
        flush=True,
    )


if __name__ == "__main__":
    main()
