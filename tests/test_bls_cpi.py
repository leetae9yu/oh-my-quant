import pandas as pd
import pytest

from omq.data.sources import parse_bls_cpi

HEADER = "series_id        \tyear\tperiod\t       value\tfootnote_codes\r\n"


def test_keeps_only_monthly_nsa_rows() -> None:
    text = HEADER + (
        "CUSR0000SA0      \t2020\tM01\t      258.00\t\r\n"
        "CUUR0000SA0      \t2020\tM02\t      258.68\t\r\n"
        "CUUR0000SA0      \t2020\tM01\t      257.97\t\r\n"
        "CUUR0000SA0      \t2020\tM13\t      258.81\t\r\n"
    )
    out = parse_bls_cpi(text)
    assert out["date"].tolist() == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")]
    assert out["cpi"].tolist() == [257.97, 258.68]


def test_unpublished_month_is_missing_not_filled() -> None:
    text = HEADER + (
        "CUUR0000SA0      \t2025\tM09\t     324.80\t\r\n"
        "CUUR0000SA0      \t2025\tM10\t           -\tX\r\n"
    )
    out = parse_bls_cpi(text)
    assert out["cpi"].isna().tolist() == [False, True]
    assert out["footnote"].tolist() == ["", "X"]


def test_rejects_missing_series() -> None:
    with pytest.raises(ValueError, match="no monthly rows"):
        parse_bls_cpi(HEADER + "CUSR0000SA0      \t2020\tM01\t      258.00\t\r\n")
