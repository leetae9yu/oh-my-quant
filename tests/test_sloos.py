from datetime import date

import pytest

from omq.data.sloos import (
    SloosSourceError, chart_url, credit_reading, parse_chart, report_urls,
)


def test_index_includes_2017_transitional_release_paths() -> None:
    # Given: the 2017 spring-to-autumn reports use /data/sloos/YYYYMM/.
    ordinary = [
        f'<a href="/boarddocs/SnLoanSurvey/{year}{month:02d}/default.htm">'
        for year in range(1999, 2008) for month in range(1, 13)
    ][:107]
    transitional = [
        f'<a href="/data/sloos/2017{month}/default.htm">'
        for month in ("05", "08", "10")
    ]

    # When: the Federal Reserve archive index is parsed.
    releases = report_urls("".join(ordinary + transitional))

    # Then: no historical quarter disappears during the URL migration.
    assert len(releases) == 110
    assert "https://www.federalreserve.gov/data/sloos/201705/default.htm" in releases


def test_ascii_release_uses_current_rows_in_both_panels() -> None:
    # Given: preceding quarters contradict the latest domestic-bank signal.
    chart = """Figure 1: C&I
Panel 1: Net Tightening
99:3 -5.00 2.00
99:4 9.10 1.90
Panel 2: Rate Spreads
99:4 23.60 -1.90
Panel 3: Stronger Demand
99:3 11.00 2.00
99:4 -1.80 -3.80
Figure 2: Households
"""

    # When: the November 1999 chart is read as a dated release.
    reading = credit_reading(
        "https://www.federalreserve.gov/boarddocs/SnLoanSurvey/199911/default.htm",
        "https://www.federalreserve.gov/boarddocs/SnLoanSurvey/199911/data.txt",
        chart,
        "Last update: November 22, 1999",
    )

    # Then: the reading is available by December, before January 2000 funding.
    assert (reading.available, reading.tightening, reading.stronger_demand) == (
        date(1999, 12, 1), 9.10, -1.80,
    )
    assert reading.contraction


def test_html_release_ignores_revised_prior_rows_and_lags_publication() -> None:
    # Given: a full-history release with a changed old row and a new survey.
    chart = """<h4>Figure 1: C&amp;I loans</h4><table>
<tr><th>1999:4</th><td>25</td><td>1</td><td>0</td><td>0</td><td>-20</td><td>0</td></tr>
<tr><th>2007:2</th><td>-3.70</td><td>1.90</td><td>-52.80</td>
<td>-37.20</td><td>-22.60</td><td>-19.20</td></tr></table>
<h4>Figure 2: Mortgages</h4>"""

    # When: the April 2007 survey's archived May report is read.
    reading = credit_reading(
        "https://www.federalreserve.gov/boarddocs/snloansurvey/200705/default.htm",
        "https://www.federalreserve.gov/boarddocs/snloansurvey/200705/chartdata.htm",
        chart,
        "Last update: May 17, 2007",
    )

    # Then: June funding sees only the latest row, not the changed 1999 row.
    assert (reading.available, reading.quarter, reading.contraction) == (
        date(2007, 6, 1), "2007:2", False,
    )
    assert (reading.tightening, reading.stronger_demand) == (-3.70, -22.60)


def test_2017_transition_normalizes_quarter_notation() -> None:
    # Given: the Federal Reserve migration labels Figure 1 quarters :Q2.
    chart = """Figure 1<table><tr><th>2017:Q2</th>
<td>-2.8</td><td>-2.9</td><td>-11.4</td><td>-10.3</td>
<td>-6.9</td><td>-8.7</td></tr></table>Figure 2"""

    # When: the May 2017 release is interpreted.
    reading = credit_reading(
        "https://www.federalreserve.gov/data/sloos/201705/default.htm",
        "https://www.federalreserve.gov/data/sloos/201705/chartdata.htm",
        chart,
        "Last Update: May 8, 2017",
    )

    # Then: it remains a second-quarter reading usable in June.
    assert (reading.quarter, reading.available) == ("2017:2", date(2017, 6, 1))


def test_report_url_survey_month_cannot_precede_later_publication() -> None:
    # Given: January's URL was last updated on February 3, after February
    # funding in Korean time.
    chart = """Figure 1<table><tr><th>2025:1</th>
<td>6.2</td><td>11.1</td><td>-9.4</td><td>-8.2</td>
<td>9.4</td><td>3.2</td></tr></table>Figure 2"""

    # When: the URL and report page's own update are evaluated together.
    reading = credit_reading(
        "https://www.federalreserve.gov/data/sloos/sloos-202501.htm",
        "https://www.federalreserve.gov/data/sloos/sloos-202501-chart-data.htm",
        chart,
        "Last Update: February 03, 2025",
    )

    # Then: the signal is unavailable until March, avoiding a February leak.
    assert reading.available == date(2025, 3, 1)


def test_last_us_day_update_cannot_leak_into_next_kst_funding() -> None:
    # Given: January 31's US update may arrive after February 1 at 09:00 KST.
    chart = """Figure 1<table><tr><th>2022:1</th>
<td>1</td><td>1</td><td>0</td><td>0</td>
<td>-1</td><td>0</td></tr></table>Figure 2"""

    # When: the update's unknown exact US clock time receives a two-day margin.
    reading = credit_reading(
        "https://www.federalreserve.gov/data/sloos/sloos-202201.htm",
        "https://www.federalreserve.gov/data/sloos/sloos-202201-charts-data.htm",
        chart,
        "Last Update: January 31, 2022",
    )

    # Then: February funding uses the previous survey, not the new one.
    assert reading.available == date(2022, 3, 1)


def test_incomplete_source_fails_instead_of_using_other_lending_series() -> None:
    # Given: the newest HTML row lacks the domestic demand column.
    chart = """Figure 1<table><tr><th>2025:1</th><td>10</td><td>0</td></tr></table>
Figure 2"""

    # When/Then: missing data cannot become a trading signal.
    with pytest.raises(SloosSourceError, match="six columns"):
        parse_chart(chart, "https://www.federalreserve.gov/example.htm")


@pytest.mark.parametrize(
    "report", [
        '<a href="data.txt">Chart data (ASCII)</a>',
        '<a href=data.txt>Chart data (ASCII)</a>',
    ],
)
def test_chart_link_resolves_release_relative_url(report: str) -> None:
    # Given: a pre-2000 report links ASCII with or without quoted HTML href.

    # When: the actual release path resolves its source URL.
    source = chart_url(
        "https://www.federalreserve.gov/boarddocs/SnLoanSurvey/199911/default.htm",
        report,
    )

    # Then: the intended original archived chart, not a revised series, is used.
    assert source == "https://www.federalreserve.gov/boarddocs/SnLoanSurvey/199911/data.txt"


def test_chart_link_accepts_2022_charts_data_filename() -> None:
    # Given: the January 2022 release uses a pluralized chart filename.
    report = '<a href="/data/sloos/sloos-202201-charts-data.htm">Chart data</a>'

    # When: the contemporaneous report is scanned for Figure 1 data.
    source = chart_url(
        "https://www.federalreserve.gov/data/sloos/sloos-202201.htm", report,
    )

    # Then: the nonstandard real archived page is found, not silently skipped.
    assert source == "https://www.federalreserve.gov/data/sloos/sloos-202201-charts-data.htm"
