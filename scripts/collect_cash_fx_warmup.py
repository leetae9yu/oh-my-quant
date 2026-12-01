"""Collect the C2 1984-1985 warmup without rewriting frozen H2 FX inputs."""

from pathlib import Path

import pandas as pd

from omq.data.wrds_conn import connect, query

OUT = Path(__file__).resolve().parents[1] / "data/raw/fx_gbp_daily_c2_warmup.parquet"


def main() -> None:
    with connect() as db:
        frame = query(db, """
            SELECT datadate AS date, tocurd, exrattpd, exratd
            FROM comp.g_exrt_dly
            WHERE tocurd IN ('KRW', 'USD')
              AND datadate BETWEEN DATE '1984-01-01' AND DATE '1985-12-30'
            ORDER BY datadate, tocurd, exrattpd
        """)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["exratd"] = frame["exratd"].astype(float)
    frame.to_parquet(OUT, index=False)
    print(f"C2 FX WARMUP rows={len(frame)} first={frame.date.min()} last={frame.date.max()}", flush=True)


if __name__ == "__main__":
    main()
