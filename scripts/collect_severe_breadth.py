"""Save the monthly Nasdaq severe-breadth warning (aggregates only).

Usage: uv run python -m scripts.collect_severe_breadth
Runs the existing point-in-time top-500 breadth query and writes
data/raw/nasdaq_severe_breadth.parquet with, per funding month, the warning
computed from the previous completed month (>= 25% of complete 21-session
histories lost 10%). The file is gitignored; no security rows are stored.
"""

from pathlib import Path

import pandas as pd

from omq.data.wrds_conn import connect, query
from omq.strategies.nasdaq_breadth import severe_warning
from scripts.check_nasdaq_breadth import SQL

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with connect() as db:
        breadth = query(db, SQL)
    if (breadth["complete"] < 475).any():
        raise ValueError("Nasdaq breadth coverage below the fixed 475/500 gate")
    session = pd.to_datetime(breadth["session"])
    funding_month = (session + pd.offsets.MonthBegin(1)).dt.strftime("%Y-%m")
    table = pd.DataFrame({
        "month": funding_month,
        "warning": [
            severe_warning(int(s), int(c))
            for s, c in zip(breadth["severe_losers"], breadth["complete"], strict=True)
        ],
    })
    table.to_parquet(ROOT / "data/raw/nasdaq_severe_breadth.parquet", index=False)
    print(f"months={len(table)} warnings={int(table['warning'].sum())}")


if __name__ == "__main__":
    main()
