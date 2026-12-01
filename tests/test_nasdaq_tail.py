"""HTTP is mocked at the byte boundary; the real parsers and return math run."""

from io import BytesIO
from datetime import date
import json
from typing import Callable, cast
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import pandas as pd
import pytest

from omq.data import nasdaq_tail


@pytest.fixture
def public_feeds(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: two closes straddling New Year, plus a future payment on an ex-date.
    sheet = [
        ("TICKER", "EX-DATE", "PAYABLE DATE", "DIVIDEND ($)", "UNRELATED"),
        ("SPY", "01/02/2026", "02/02/2026", "2.0", "ignored"),
        ("BIL", "01/02/2026", "01/07/2026", "0.5", "ignored"),
        ("SPY", "12/19/2025", "01/30/2026", "1.0", "outside range"),
        ("XLK", "01/02/2026", "01/07/2026", "0.25", "issuer fund"),
        ("XYZ", "01/02/2026", "01/07/2026", "99.0", "other fund"),
    ]
    workbook = BytesIO()
    strings = list(dict.fromkeys(value for row in sheet for value in row))
    rows = "".join(
        f'<row r="{i}">' + "".join(
            f'<c r="{chr(65 + j)}{i}" t="s"><v>{strings.index(value)}</v></c>'
            for j, value in enumerate(row)
        ) + "</row>"
        for i, row in enumerate(sheet, start=1)
    )
    with ZipFile(workbook, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            + 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            + '<sheets><sheet name="dividend" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            + "".join(f"<si><t>{value}</t></si>" for value in strings) + "</sst>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            + f"<sheetData>{rows}</sheetData></worksheet>",
        )
    prices = {
        "SPY": (100.0, 98.0), "QQQ": (200.0, 198.0),
        "TLT": (80.0, 79.75), "GLD": (300.0, 303.0),
        "BIL": (91.0, 90.5),
    }

    def get(url: str) -> bytes:
        if url == nasdaq_tail.SSGA:
            return workbook.getvalue()
        parsed = urlsplit(url)
        ticker, table = parsed.path.split("/")[-2:]
        if table == "historical":
            params = parse_qs(parsed.query)
            assert params["assetclass"] == ["etf"]
            assert params["fromdate"] == ["2025-12-31"]
            assert params["todate"] == ["2026-01-02"]
            rows = [
                {"date": "01/02/2026", "close": f"${prices[ticker][1]:,.2f}", "volume": "12"},
                {"date": "12/31/2025", "close": f"${prices[ticker][0]:,.2f}", "volume": "13"},
            ]
            data = {"symbol": ticker, "totalRecords": 2, "tradesTable": {"rows": rows}}
        else:
            assert table == "dividends"
            rows = {
                "QQQ": [{"exOrEffDate": "01/02/2026", "paymentDate": "01/08/2026",
                         "amount": "$3.00", "type": "Cash", "currency": "USD"}],
                "TLT": [{"exOrEffDate": "01/02/2026", "paymentDate": "01/06/2026",
                         "amount": "$0.25", "type": "Cash", "currency": "USD"}],
            }[ticker]
            data = {"dividends": {"rows": rows}}
        return json.dumps({"status": {"rCode": 200}, "data": data}).encode()

    monkeypatch.setattr(nasdaq_tail, "_get", get)


@pytest.mark.usefixtures("public_feeds")
def test_collect_tail_returns_only_raw_closes_and_ex_date_cash() -> None:
    # When: fetch the two-session 2025/2026 boundary window.
    tail = nasdaq_tail.collect_tail("2025-12-31", "2026-01-02")

    # Then: only ex-date cash is included; a payment after the end is retained.
    current = tail.prices.loc[tail.prices["date"] == "2026-01-02"].set_index("ticker")
    assert set(current.index) == set(nasdaq_tail.TICKERS)
    assert current.loc["SPY", "close"] == pytest.approx(98)
    assert list(tail.prices.columns) == ["ticker", "date", "close"]
    assert tail.distributions.set_index("ticker").loc["SPY", "pay_date"] == pd.Timestamp("2026-02-02")
    assert set(tail.distributions["ticker"]) == {"SPY", "QQQ", "TLT", "BIL"}


@pytest.mark.usefixtures("public_feeds")
def test_issuer_parser_selects_xlk_without_leaking_other_funds() -> None:
    # Given: the workbook contains SPY, BIL, XLK and unrelated distributions.
    # When: XLK alone is requested across its ex-date.
    rows = nasdaq_tail.issuer_dividends(
        date(2025, 12, 31), date(2026, 1, 2), ("XLK",)
    )
    # Then: the payment date remains distinct from the ex-date.
    assert rows[["ticker", "amount"]].iloc[0].to_dict() == {
        "ticker": "XLK", "amount": 0.25,
    }
    assert rows["pay_date"].iloc[0] == pd.Timestamp("2026-01-07")


@pytest.mark.usefixtures("public_feeds")
def test_raw_close_plus_ex_date_cash_yields_single_total_return() -> None:
    # Given: raw previous/current closes and ex-date cash crossing a payment boundary.
    tail = nasdaq_tail.collect_tail("2025-12-31", "2026-01-02")
    prices = tail.prices.pivot(index="date", columns="ticker", values="close")
    cash = tail.distributions.set_index("ticker")["amount"]

    # When: the downstream definition adds cash once to the unadjusted close.
    price_return = prices.loc["2026-01-02"] / prices.loc["2025-12-31"] - 1
    total_return = (prices.loc["2026-01-02"] + cash.reindex(prices.columns).fillna(0)) / prices.loc["2025-12-31"] - 1

    # Then: the ex-date price drop and later payment do not double count cash.
    assert price_return.to_dict()["SPY"] == pytest.approx(-0.02)
    assert total_return.to_dict() == pytest.approx({
        "SPY": 0, "QQQ": 0.005, "TLT": 0, "GLD": 0.01, "BIL": 0,
    })


@pytest.mark.usefixtures("public_feeds")
def test_collect_tail_rejects_ex_date_without_trading_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the issuer's claimed ex-date cannot be matched to the price feed.
    original = cast(
        Callable[[date, date], pd.DataFrame],
        getattr(nasdaq_tail, "issuer_dividends"),
    )

    def shifted(start: date, end: date) -> pd.DataFrame:
        rows = original(start, end)
        rows.loc[rows["ticker"] == "SPY", "ex_date"] = pd.Timestamp("2026-01-01")
        return rows

    monkeypatch.setattr(nasdaq_tail, "issuer_dividends", shifted)

    # When/Then: missing ex-date cash must never disappear from total return.
    with pytest.raises(ValueError, match="ex-date missing"):
        _ = nasdaq_tail.collect_tail("2025-12-31", "2026-01-02")


@pytest.mark.usefixtures("public_feeds")
def test_collect_tail_rejects_successful_empty_nasdaq_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: Nasdaq acknowledges SPY but returns zero sessions for a past range.
    original = cast(Callable[[str], bytes], getattr(nasdaq_tail, "_get"))

    def empty_spy(url: str) -> bytes:
        if "/SPY/historical?" in url:
            return json.dumps({"status": {"rCode": 200}, "data": {
                "symbol": "SPY", "totalRecords": 0, "tradesTable": {"rows": []},
            }}).encode()
        return original(url)

    monkeypatch.setattr(nasdaq_tail, "_get", empty_spy)

    # When/Then: a successful HTTP/JSON response cannot silently produce an empty tail.
    with pytest.raises(ValueError, match="Invalid Nasdaq close"):
        _ = nasdaq_tail.collect_tail("2025-12-31", "2026-01-02")


@pytest.mark.usefixtures("public_feeds")
def test_collect_tail_rejects_an_unfinished_requested_month(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the vendor only has Friday January 2, not Monday January 5.
    original = cast(Callable[[str], bytes], getattr(nasdaq_tail, "_get"))

    def stale_history(url: str) -> bytes:
        return original(url.replace("todate=2026-01-05", "todate=2026-01-02"))

    monkeypatch.setattr(nasdaq_tail, "_get", stale_history)

    # When/Then: an incomplete future month cannot masquerade as forward evidence.
    with pytest.raises(ValueError, match="Incomplete Nasdaq date coverage"):
        _ = nasdaq_tail.collect_tail("2025-12-31", "2026-01-05")
