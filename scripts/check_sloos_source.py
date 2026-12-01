"""Audit each archived SLOOS C&I chart before testing a loan-supply warning.

Usage: uv run python -m scripts.check_sloos_source
No release/chart contents or individual-security observations are persisted.
The month after each report's Last Update is an availability proxy, not a
verified initial-publication date or independently archived first-file vintage.
"""

from collections import Counter
import sys

from omq.data.sloos import (
    INDEX, CreditReading, SloosSourceError, chart_url, credit_reading,
    get_text, report_urls,
)


def collect_readings(*, show_sources: bool = False) -> list[CreditReading]:
    """Reject missing quarterly source rows instead of silently backfilling."""
    releases: list[CreditReading] = []
    skipped = []
    for report_url in report_urls(get_text(INDEX)):
        report = get_text(report_url)
        chart = chart_url(report_url, report)
        if chart is None or "sloos-202009-chart-data.htm" in chart:
            # September 2020 is a supplemental pandemic survey with no
            # regular Figure 1. All four 1999 reports have usable data.
            if "sloos-202009.htm" not in report_url:
                raise SloosSourceError(report_url, "regular quarterly chart missing")
            skipped.append(report_url)
            continue
        reading = credit_reading(report_url, chart, get_text(chart), report)
        releases.append(reading)
        if show_sources:
            print(
                f"SOURCE {report_url} available={reading.available} "
                f"quarter={reading.quarter} tightening={reading.tightening:.2f} "
                f"demand={reading.stronger_demand:.2f} alarm={int(reading.contraction)}",
                file=sys.stderr,
            )
    counts = Counter(
        (int(r.quarter.split(":")[0]) % 100, int(r.quarter.split(":")[1]))
        for r in releases
    )
    expected = {
        (year % 100, quarter)
        for year in range(1999, 2026)
        for quarter in range(1, 5)
    }
    missing = sorted(expected - counts.keys())
    extra = sorted(counts.keys() - expected)
    print(
        f"SUMMARY reports={len(releases) + len(skipped)} "
        f"readings={len(releases)} unique_quarters={len(counts)} "
        f"skipped={skipped} missing={missing} extra={extra} "
        f"duplicate_quarters={sorted(k for k, n in counts.items() if n > 1)}",
        file=sys.stderr,
    )
    if missing or extra or len(releases) + len(skipped) != 110:
        raise SloosSourceError(INDEX, "incomplete archived quarterly C&I series")
    return releases


def main() -> None:
    collect_readings(show_sources=True)


if __name__ == "__main__":
    main()
