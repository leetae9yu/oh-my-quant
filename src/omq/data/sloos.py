"""Release-dated Federal Reserve SLOOS C&I credit-supply observations.

Read the latest row of each archived release, never the subsequently revised
historical rows in a newer chart. Availability is conservatively proxied by
the first day of the month after the report page's ``Last Update`` month.
URL months sometimes identify a survey before its later publication; neither
date verifies the first vintage.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from html import unescape
import re
from urllib.parse import urljoin
from urllib.request import Request, urlopen

INDEX = "https://www.federalreserve.gov/data/sloos.htm"
_PERIOD = re.compile(r"(?:19|20)?\d{2}:Q?[1-4]")
_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
_CELL = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.I | re.S)


@dataclass(frozen=True, slots=True)
class SloosSourceError(ValueError):
    """A release cannot supply an unambiguous archived C&I reading."""

    url: str
    reason: str

    def __str__(self) -> str:
        return f"{self.url}: {self.reason}"


@dataclass(frozen=True, slots=True)
class CreditReading:
    """Net percentages for domestic banks lending to large/middle-market firms."""

    available: date
    quarter: str
    tightening: float
    stronger_demand: float
    source: str

    @property
    def contraction(self) -> bool:
        return self.tightening > 0 and self.stronger_demand < 0


def get_text(url: str) -> str:
    """Fetch a public original-release page without persisting source rows."""
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def report_urls(index: str) -> list[str]:
    """Only enumerate dated release pages linked by the Federal Reserve."""
    hrefs = re.findall(
        r'href=["\']([^"\']*(?:(?:SnLoanSurvey|sloos)/\d{6}/default\.htm'
        r'|sloos-\d{6}\.htm))["\']', index, re.I,
    )
    selected = sorted({
        urljoin(INDEX, href) for href in hrefs
        if (match := re.search(r"((?:19|20)\d{4})", href))
        and "199901" <= match.group(1) <= "202512"
    })
    if len(selected) != 110:
        raise SloosSourceError(INDEX, f"expected 110 archived 1999–2025 releases, got {len(selected)}")
    return selected


def chart_url(report_url: str, report: str) -> str | None:
    """Locate the contemporaneous chart rather than a historical download."""
    chart_name = r"(?:chartdata(?:\.txt|\.htm)|charts?-data\.htm|data\.txt)"
    links = re.findall(
        rf'href\s*=\s*(?:["\']([^"\']*{chart_name})["\']|([^\s>"\']*{chart_name}))',
        report, re.I,
    )
    urls = {urljoin(report_url, quoted or bare) for quoted, bare in links}
    if len(urls) > 1:
        raise SloosSourceError(report_url, f"ambiguous chart links: {sorted(urls)}")
    return next(iter(urls), None)


def parse_chart(chart: str, source: str) -> tuple[str, float, float]:
    """Parse Figure 1's latest domestic C&I standards and demand values."""
    start = re.search(r"Figure\s+1\b", chart, re.I)
    if start is None:
        raise SloosSourceError(source, "Figure 1 C&I chart missing")
    later = re.search(r"Figure\s+2\b", chart[start.end():], re.I)
    section = chart[start.start(): start.end() + later.start()] if later else chart[start.start():]
    if source.lower().endswith(".txt"):
        parts = re.split(r"Panel\s+[123]\s*:", section, flags=re.I)
        if len(parts) < 4:
            raise SloosSourceError(source, "three Figure 1 panels missing")
        samples: list[tuple[str, float]] = []
        for panel in (parts[1], parts[3]):
            rows = re.findall(
                r"(?m)^\s*((?:\d{2}|\d{4}):[1-4])\s+(-?\d+(?:\.\d+)?)",
                panel,
            )
            if not rows:
                raise SloosSourceError(source, "latest ASCII panel row missing")
            period, value = rows[-1]
            samples.append((period, float(value)))
        if samples[0][0] != samples[1][0]:
            raise SloosSourceError(source, "standards and demand quarters differ")
        return samples[0][0], samples[0][1], samples[1][1]
    rows: list[list[str]] = []
    for row in _ROW.findall(section):
        values = [
            unescape(re.sub(r"<[^>]+>", "", cell)).replace("\xa0", " ").strip()
            for cell in _CELL.findall(row)
        ]
        if values and _PERIOD.fullmatch(values[0]):
            rows.append(values)
    if not rows or len(rows[-1]) != 7:
        raise SloosSourceError(source, "latest HTML Figure 1 row lacks six columns")
    period, standards, _, _, _, demand, _ = rows[-1]
    try:
        return period.replace(":Q", ":"), float(standards), float(demand)
    except ValueError as exc:
        raise SloosSourceError(source, "non-numeric latest C&I values") from exc


def credit_reading(
    report_url: str, source: str, chart: str, report: str,
) -> CreditReading:
    """Wait past the US update date, then until a completed KST funding month."""
    match = re.search(r"(?:/|sloos-)((?:19|20)\d{4})(?:/|\.htm)", report_url, re.I)
    if match is None:
        raise SloosSourceError(report_url, "dated report URL missing")
    year, month = int(match.group(1)[:4]), int(match.group(1)[4:])
    if not 1 <= month <= 12:
        raise SloosSourceError(report_url, "invalid report month")
    update = re.search(
        r"Last\s+Updated?\s*:\s*([A-Z][a-z]+)\s+(\d{1,2}),?\s+(\d{4})",
        report, re.I,
    )
    if update is None:
        raise SloosSourceError(report_url, "page Last Update date missing")
    try:
        updated = datetime.strptime(" ".join(update.groups()), "%B %d %Y").date()
    except ValueError as exc:
        raise SloosSourceError(report_url, "invalid Last Update date") from exc
    # A US update on the month's final day can reach Korea after 09:00
    # on the following month's first funding morning.
    latest_month = max(date(year, month, 1), (updated + timedelta(days=2)).replace(day=1))
    available = date(
        latest_month.year + (latest_month.month == 12),
        latest_month.month % 12 + 1, 1,
    )
    quarter, standards, demand = parse_chart(chart, source)
    quarter_year = int(quarter.split(":")[0])
    if quarter_year < 100:
        quarter_year += 1900 if quarter_year >= 90 else 2000
    if quarter_year != year or int(quarter.split(":")[1]) != (month - 1) // 3 + 1:
        raise SloosSourceError(source, "chart's latest survey quarter differs from report date")
    return CreditReading(available, quarter, standards, demand, source)
