"""Parse bounded CFTC Legacy Futures Only position rows without aggregation."""

import csv
from io import BytesIO, TextIOWrapper
from zipfile import ZipFile

CODES = frozenset(("209741", "209742", "209747", "20974+"))
FIELDS = (
    "Open Interest (All)",
    "Noncommercial Positions-Long (All)",
    "Noncommercial Positions-Short (All)",
)
MAX_BYTES = 32_000_000


def nasdaq_rows(payload: bytes) -> list[tuple[str, str, int, int, int]]:
    """Parse exactly the required Legacy futures-only fields from one ZIP."""
    with ZipFile(BytesIO(payload)) as archive:
        names = archive.namelist()
        if len(names) != 1 or archive.getinfo(names[0]).file_size > MAX_BYTES:
            raise ValueError("Unexpected annual archive members or decompressed size")
        with archive.open(names[0]) as member:
            reader = csv.DictReader(TextIOWrapper(member, encoding="utf-8-sig", newline=""))
            required = {"CFTC Contract Market Code", "As of Date in Form YYYY-MM-DD", *FIELDS}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("Missing required Legacy futures-only columns")
            return [
                (
                    row["As of Date in Form YYYY-MM-DD"].strip(),
                    row["CFTC Contract Market Code"].strip(),
                    int(row[FIELDS[0]].strip()),
                    int(row[FIELDS[1]].strip()),
                    int(row[FIELDS[2]].strip()),
                )
                for row in reader
                if row["CFTC Contract Market Code"].strip() in CODES
            ]


def spot(
    rows: list[tuple[str, str, int, int, int]], day: str, code: str,
) -> tuple[int, int, int]:
    """Require a unique matching contract; never sum an overlapping code."""
    matches = [(oi, long, short) for date, contract, oi, long, short in rows
               if date == day and contract == code]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {day} {code} row, got {len(matches)}")
    return matches[0]
