"""Public ETF closes and cash distributions for a forward holdout.

Nasdaq historical closes are raw, unadjusted prices:
https://api.nasdaq.com/api/quote/{ticker}/historical?assetclass=etf&limit=...
    &fromdate=YYYY-MM-DD&todate=YYYY-MM-DD
QQQ/TLT cash distributions (ex-date and payment date):
https://api.nasdaq.com/api/quote/{ticker}/dividends?assetclass=etf
SPY/BIL issuer distributions (TICKER, EX-DATE, PAYABLE DATE, DIVIDEND ($)):
https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx

GLD pays no cash distributions. Nasdaq does not list non-Nasdaq SPY/BIL
distributions. These public feeds can change, omit or revise rows; issuer
workbook availability and Nasdaq history limits constrain reproducibility.
Dates are US trading/session dates, not KST timestamps. The first return for
each ticker is missing without a prior close. For a local 2025 CRSP overlap,
fetch 2025 prices and compare total_return with dlyret, price_return with
dlyretx, and ex-date amounts with dlyorddivamt; differences can reflect
other distributions, CRSP adjustments or vendor definitions. Do not add
cash to a dividend-adjusted close or treat pay-date cash as ex-date return.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from http.client import HTTPResponse
from io import BytesIO
import json
from typing import TypeGuard, cast
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd

TICKERS = ("SPY", "QQQ", "TLT", "GLD", "BIL")
NASDAQ = "https://api.nasdaq.com/api/quote"
SSGA = (
    "https://www.ssga.com/library-content/products/fund-data/etfs/us/"
    "spdr-etf-historical-distributions.xlsx"
)
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nasdaq.com",
}


@dataclass(frozen=True, slots=True)
class ETFTail:
    """Raw USD closes and cash distributions, with no derived return series."""

    prices: pd.DataFrame  # ticker, date, close
    distributions: pd.DataFrame  # ticker, ex_date, pay_date, amount


def _get(url: str) -> bytes:
    request = Request(url, headers=_HEADERS)
    response = cast(HTTPResponse, urlopen(request, timeout=60))
    with response:
        return response.read()


def _json_dict(value: object) -> TypeGuard[dict[str, object]]:
    # json.loads only creates string-keyed dictionaries.
    return isinstance(value, dict)


def _list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _nasdaq_rows(
    url: str, table: str, fields: tuple[str, ...],
) -> tuple[str, int, list[dict[str, str]]]:
    """Validate the small JSON subset consumed from Nasdaq."""
    decoded = cast(object, json.loads(_get(url)))
    if not _json_dict(decoded):
        raise ValueError(f"Invalid Nasdaq response for {url}")
    raw_status = decoded.get("status")
    if not _json_dict(raw_status):
        raise ValueError(f"Nasdaq rejected {url}: {raw_status}")
    if raw_status.get("rCode") != 200:
        raise ValueError(f"Nasdaq rejected {url}: {raw_status}")
    raw_data = decoded.get("data")
    if not _json_dict(raw_data):
        raise ValueError(f"Missing Nasdaq data for {url}")
    raw_content = raw_data.get(table)
    if not _json_dict(raw_content):
        raise ValueError(f"Missing Nasdaq {table} for {url}")
    raw_rows: object = raw_content.get("rows")
    if raw_rows is None:
        raw_rows = []
    if not _list(raw_rows):
        raise ValueError(f"Invalid Nasdaq rows for {url}")
    rows: list[dict[str, str]] = []
    for raw in raw_rows:
        if not _json_dict(raw):
            raise ValueError(f"Invalid Nasdaq row for {url}")
        selected: dict[str, str] = {}
        for field in fields:
            value = raw.get(field)
            if not isinstance(value, str):
                raise ValueError(f"Missing Nasdaq {field} for {url}")
            selected[field] = value
        rows.append(selected)
    symbol = raw_data.get("symbol", "")
    count = raw_data.get("totalRecords", len(rows))
    if not isinstance(symbol, str) or not isinstance(count, int):
        raise ValueError(f"Invalid Nasdaq metadata for {url}")
    return symbol, count, rows


def nasdaq_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    # Request enough rows for every calendar day; reject silent truncation.
    limit = (end - start).days + 1
    url = (
        f"{NASDAQ}/{ticker}/historical?assetclass=etf&limit={limit}"
        f"&fromdate={start.isoformat()}&todate={end.isoformat()}"
    )
    symbol, count, rows = _nasdaq_rows(url, "tradesTable", ("date", "close"))
    if symbol != ticker or len(rows) < count:
        raise ValueError(f"Incomplete Nasdaq history for {ticker}")
    frame = pd.DataFrame(
        [(ticker, row["date"], row["close"]) for row in rows],
        columns=["ticker", "date", "close"],
    )
    frame["date"] = pd.to_datetime(frame["date"], format="%m/%d/%Y")
    frame["close"] = pd.to_numeric(frame["close"].str.replace("$", "", regex=False).str.replace(",", "", regex=False))
    if frame.empty or frame["close"].isna().any() or (frame["close"] <= 0).any():
        raise ValueError(f"Invalid Nasdaq close for {ticker}")
    if frame["date"].duplicated().any() or not frame["date"].between(start.isoformat(), end.isoformat()).all():
        raise ValueError(f"Invalid Nasdaq session dates for {ticker}")
    observed = [datetime.strptime(row["date"], "%m/%d/%Y").date() for row in rows]
    expected_end = end
    while expected_end.weekday() > 4:
        expected_end -= timedelta(days=1)
    if (min(observed) - start).days > 7 or max(observed) < expected_end:
        raise ValueError(f"Incomplete Nasdaq date coverage for {ticker}")
    return frame.sort_values("date").reset_index(drop=True)


def _nasdaq_dividends(ticker: str, start: date, end: date) -> pd.DataFrame:
    _, _, rows = _nasdaq_rows(
        f"{NASDAQ}/{ticker}/dividends?assetclass=etf", "dividends",
        ("exOrEffDate", "paymentDate", "amount", "type", "currency"),
    )
    frame = pd.DataFrame(
        [(ticker, row["exOrEffDate"], row["paymentDate"], row["amount"])
         for row in rows if row["type"] == "Cash" and row["currency"] == "USD"],
        columns=["ticker", "ex_date", "pay_date", "amount"],
    )
    frame["ex_date"] = pd.to_datetime(frame["ex_date"], format="%m/%d/%Y")
    frame = frame.loc[frame["ex_date"].between(start.isoformat(), end.isoformat())].copy()
    frame["pay_date"] = pd.to_datetime(frame["pay_date"], format="%m/%d/%Y")
    frame["amount"] = pd.to_numeric(frame["amount"].str.replace("$", "", regex=False).str.replace(",", "", regex=False))
    return frame


def issuer_dividends(
    start: date, end: date, tickers: tuple[str, ...] = ("SPY", "BIL"),
) -> pd.DataFrame:
    """Read only the issuer's required sheet columns without an XLSX dependency."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    with ZipFile(BytesIO(_get(SSGA))) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        sheet = next(s for s in workbook.iter(f"{ns}sheet") if s.get("name") == "dividend")
        relationships = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        sheet_id = sheet.attrib[f"{rel_ns}id"]
        target = next(
            r.attrib["Target"] for r in relationships
            if r.attrib["Id"] == sheet_id
        )
        path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
        strings = [
            "".join(t.text or "" for t in item.iter(f"{ns}t"))
            for item in ET.fromstring(book.read("xl/sharedStrings.xml"))
        ] if "xl/sharedStrings.xml" in book.namelist() else []
        records: list[tuple[str, ...]] = []
        columns: dict[str, str] = {}
        required = {"TICKER", "EX-DATE", "PAYABLE DATE", "DIVIDEND ($)"}
        for element in ET.fromstring(book.read(path)).iter(f"{ns}row"):
            cells: dict[str, str] = {}
            for cell in element.findall(f"{ns}c"):
                column = cell.attrib["r"].rstrip("0123456789")
                value = cell.find(f"{ns}v")
                if cell.get("t") == "inlineStr":
                    text = "".join(t.text or "" for t in cell.iter(f"{ns}t"))
                elif value is not None and value.text is not None:
                    text = strings[int(value.text)] if cell.get("t") == "s" else value.text
                else:
                    continue
                cells[column] = text
            if not columns:
                columns = {header: col for col, header in cells.items() if header in required}
                if set(columns) != required:
                    raise ValueError("Missing State Street distribution columns")
            elif cells.get(columns["TICKER"]) in tickers:
                records.append(tuple(cells[columns[name]] for name in
                                     ("TICKER", "EX-DATE", "PAYABLE DATE", "DIVIDEND ($)")))
    frame = pd.DataFrame(records, columns=["ticker", "ex_date", "pay_date", "amount"])
    frame["ex_date"] = pd.to_datetime(frame["ex_date"], format="%m/%d/%Y")
    frame = frame.loc[frame["ex_date"].between(start.isoformat(), end.isoformat())].copy()
    frame["pay_date"] = pd.to_datetime(frame["pay_date"], format="%m/%d/%Y")
    frame["amount"] = pd.to_numeric(frame["amount"])
    return frame


def collect_tail(start: str, end: str) -> ETFTail:
    """Fetch raw rows for an inclusive US-session interval without persisting.

    Downstream total_return[t] = (raw_close[t] + cash_ex_date[t]) /
    raw_close[t-1] - 1, with no return for the first observed session.
    Payment dates are only for the separate cash-flow/receivable model.
    A December 2025-only Nasdaq request can return zero rows despite rCode
    200; request a window extending into 2026 for a local CRSP overlap.
    """
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last:
        raise ValueError("start must not exceed end")
    prices = pd.concat([nasdaq_prices(t, first, last) for t in TICKERS], ignore_index=True)
    distributions = pd.concat(
        [_nasdaq_dividends(t, first, last) for t in ("QQQ", "TLT")]
        + [issuer_dividends(first, last)],
        ignore_index=True,
    ).sort_values(["ticker", "ex_date"]).reset_index(drop=True)
    if (distributions["amount"].isna() | (distributions["amount"] <= 0)).any():
        raise ValueError("Invalid cash distribution amount")
    if distributions["pay_date"].isna().any():
        raise ValueError("Missing cash payment date")
    if distributions.duplicated(["ticker", "ex_date", "pay_date"]).any():
        raise ValueError("Duplicate cash distribution")
    sessions = prices.set_index(["ticker", "date"]).index
    ex_dates = pd.MultiIndex.from_frame(distributions[["ticker", "ex_date"]])
    if not ex_dates.isin(sessions).all():
        raise ValueError("Distribution ex-date missing from Nasdaq sessions")
    return ETFTail(prices, distributions)
