"""Bounded, fail-closed CFTC Legacy Futures Only Nasdaq-100 source audit.

Run: OPENBLAS_NUM_THREADS=1 taskset -c 0,1 uv run python -m scripts.cftc_source_gate

Reads six public annual ZIPs and one original weekly report into memory only.
The annual archive contains report dates, not first-publication timestamps.
No market labels, fitted probabilities, thresholds or trading decisions are made.
Exit 2 means the publication-vintage gate is unproven; exit 1 is an audit error.
"""

from collections import Counter
from http.client import HTTPResponse
import re
from typing import cast
from urllib.request import Request, urlopen

from omq.data.cftc_cot import MAX_BYTES, nasdaq_rows, spot

ARCHIVE = "https://www.cftc.gov/files/dea/history/deacot{}.zip"
ORIGINAL_2007 = (
    "https://www.cftc.gov/files/dea/cotarchives/2007/futures/"
    "deacmelf060507.htm"
)
OVERVIEW = (
    "https://www.cftc.gov/MarketReports/CommitmentsofTraders/"
    "AbouttheCOTReports/index.htm"
)
NOTICES = (
    "https://www.cftc.gov/MarketReports/CommitmentsofTraders/"
    "HistoricalSpecialAnnouncements/index.htm"
)
YEARS = (1999, 2000, 2007, 2012, 2023, 2025)


def fetch(url: str) -> bytes:
    """Bound network input; never persist a public archive or source page."""
    response = cast(
        HTTPResponse,
        urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=45),
    )
    with response:
        payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError(f"Source exceeds {MAX_BYTES} bytes: {url}")
    return payload


def main() -> int:
    """Publish archive evidence and reject unknown first-release availability."""
    by_year = {year: nasdaq_rows(fetch(ARCHIVE.format(year))) for year in YEARS}
    for year, rows in by_year.items():
        counts = Counter(code for _, code, *_ in rows)
        print(f"ARCHIVE {year} rows={len(rows)} codes={dict(sorted(counts.items()))}")
    assert Counter(code for _, code, *_ in by_year[1999]) == {
        "209741": 52, "209742": 28,
    }
    for day, expected in (
        ("2000-08-08", (31533, 6479, 5126)),
        ("2000-11-28", (48698, 7807, 6592)),
    ):
        actual = spot(by_year[2000], day, "209741")
        assert actual == expected, (day, actual)
        print(f"ANCHOR {day} 209741 OI/L/S={actual} matches supplied original")
    full = spot(by_year[2007], "2007-06-05", "209741")
    mini = spot(by_year[2007], "2007-06-05", "209742")
    assert full == (61701, 7032, 13957) and mini == (477255, 163399, 196888)
    original = fetch(ORIGINAL_2007).decode("utf-8", errors="replace")
    section = original.split("Code-209741", maxsplit=1)[1].split("Code-", maxsplit=1)[0]
    assert re.search(r"All\s*:\s*61,701:\s*7,032\s+13,957\b", section)
    print(f"ANCHOR 2007-06-05 209741 OI/L/S={full} original matched; mini={mini}")
    assert {"20974+", "209741", "209742"} <= {r[1] for r in by_year[2012]}
    oi_consolidated = spot(by_year[2023], "2023-06-06", "20974+")[0]
    oi_mini = spot(by_year[2023], "2023-06-06", "209742")[0]
    oi_micro = spot(by_year[2023], "2023-06-06", "209747")[0]
    assert (oi_consolidated, oi_mini, oi_micro) == (318085, 306736, 113487)
    assert abs(oi_consolidated - oi_mini - oi_micro / 10) <= 0.5
    print(f"OVERLAP 2012 consolidated/full/mini; 2023 consolidated={oi_consolidated}",
          f"mini={oi_mini} micro={oi_micro} (mini + micro/10={oi_mini + oi_micro / 10:.1f})")
    assert spot(by_year[2025], "2025-09-30", "20974+")[0] == 285789
    print("SOURCE https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalCompressed/index.htm")
    print(f"SOURCE {ORIGINAL_2007}")
    print(f"SOURCE {OVERVIEW} (biweekly until 2000; weekly after)")
    print(f"SOURCE {NOTICES} (2019/2023/2025 disruptions; revised 2025 schedule)")
    print("GATE FAIL: Tuesday archive rows have no row-level first-publication/vintage time.",
          "The 1999 weekly rows conflict with biweekly publication; two 2000 originals",
          "and one 2007 original do not bound all cohort decisions. The 2019/2023/2025",
          "disruption dates require verified release mapping, not assumed Fridays.",
          "No funding signals or next-63-session Brier scores.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
