"""Source parsing checks; network validation is the live CLI audit."""

from io import BytesIO
from zipfile import ZipFile

import pytest

from omq.data.cftc_cot import nasdaq_rows, spot


def test_nasdaq_rows_selects_codes_without_combining_overlaps() -> None:
    # Given: one archive with overlapping consolidated/mini/micro rows.
    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr(
            "annual.txt",
            "\n".join((
                "As of Date in Form YYYY-MM-DD,CFTC Contract Market Code,Open Interest (All),Noncommercial Positions-Long (All),Noncommercial Positions-Short (All)",
                "2023-06-06,20974+,318085,89542,77268",
                "2023-06-06,209742,306736,91874,83026",
                "2023-06-06,209747,113487,76571,42312",
                "2023-06-06,999999,100,20,10",
                "",
            )),
        )

    # When: the Legacy fields are parsed, with contracts kept distinct.
    rows = nasdaq_rows(payload.getvalue())

    # Then: selecting one code never adds its overlapping components.
    assert len(rows) == 3
    assert spot(rows, "2023-06-06", "20974+") == (318085, 89542, 77268)
    assert spot(rows, "2023-06-06", "209742") == (306736, 91874, 83026)


def test_spot_rejects_ambiguous_rows() -> None:
    # Given: two records with the same date and contract.
    rows = [
        ("2023-06-06", "20974+", 1, 2, 3),
        ("2023-06-06", "20974+", 4, 5, 6),
    ]

    # When/Then: the audit cannot silently select or aggregate duplicates.
    with pytest.raises(ValueError, match="exactly one"):
        _ = spot(rows, "2023-06-06", "20974+")
