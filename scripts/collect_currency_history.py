"""Collect the authorized Compustat FX history required by H2.

Usage: uv run python -m scripts.collect_currency_history
Requires the existing WRDS ~/.pgpass entry; WRDS may send a Duo push.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import override

import numpy as np
from numpy.typing import NDArray

from omq.data.sources import compustat_fx
from omq.data.wrds_conn import connect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/fx_gbp_daily_h2.parquet"
FIRST_DATE = "1985-12-31"


@dataclass(frozen=True, slots=True)
class CurrencyCollectionError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def collect() -> None:
    """Persist all available paired KRW/USD Compustat daily FX history."""
    db = connect()
    try:
        fx = compustat_fx(db, ["KRW", "USD"], FIRST_DATE)
    finally:
        db.close()
    actual = fx.loc[fx["exrattpd"] == "AR"].pivot(
        index="date", columns="tocurd", values="exratd"
    )
    paired = actual[["KRW", "USD"]].dropna()
    paired_days: NDArray[np.datetime64] = paired.index.to_numpy(
        dtype="datetime64[D]"
    )
    first = str(np.min(paired_days)) if len(paired_days) else ""
    last = str(np.max(paired_days)) if len(paired_days) else ""
    if paired.empty or first != FIRST_DATE:
        raise CurrencyCollectionError(
            "WRDS did not return the required paired H2 FX start"
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fx.to_parquet(OUT, index=False)
    print(
        f"wrote {len(fx)} FX rows with {len(paired)} paired AR dates: "
        + f"{first}..{last} -> {OUT}"
    )


if __name__ == "__main__":
    collect()
