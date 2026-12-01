"""Collect the preregistered retail ETF universe without altering legacy inputs."""

import json
from pathlib import Path

from omq.data.sources import crsp_daily, crsp_ordinary_distributions
from omq.data.wrds_conn import connect, query

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
KNOWN = {"SPY": 84398, "QQQ": 86755, "GLD": 90448, "BIL": 92027, "TLT": 89468}
ADDITIONAL = ("IEF", "IWM", "EFA")


def main() -> None:
    prices_path = RAW / "retail_universe_daily.parquet"
    distributions_path = RAW / "retail_universe_distributions.parquet"
    symbols_path = RAW / "retail_universe_symbols.json"
    if all(path.exists() for path in (prices_path, distributions_path, symbols_path)):
        print("RETAIL DATA ALREADY COLLECTED", flush=True)
        return
    with connect() as db:
        names = query(db, """
            SELECT permno, ticker, comnam, namedt, nameenddt
            FROM crsp.stocknames
            WHERE ticker IN ('IEF','IWM','EFA')
              AND nameenddt >= date '2007-01-01'
            ORDER BY ticker, namedt
        """)
        names.to_parquet(RAW / "retail_universe_name_history.parquet", index=False)
        resolved = dict(KNOWN)
        for ticker in ADDITIONAL:
            candidates = names.loc[names.ticker == ticker, "permno"].drop_duplicates()
            if len(candidates) != 1:
                raise RuntimeError(f"ETF identity is ambiguous for {ticker}: {candidates.tolist()}")
            resolved[ticker] = int(candidates.iloc[0])
        prices = crsp_daily(db, resolved.values(), "2006-01-01", "2025-12-31")
        distributions = crsp_ordinary_distributions(
            db, resolved.values(), "2006-01-01", "2025-12-31",
        )
    prices.to_parquet(prices_path, index=False)
    distributions.to_parquet(distributions_path, index=False)
    with symbols_path.open("w") as handle:
        json.dump(resolved, handle, indent=2, sort_keys=True)
    print(f"RETAIL DATA COMPLETE prices={len(prices)} distributions={len(distributions)} symbols={resolved}", flush=True)


if __name__ == "__main__":
    main()
