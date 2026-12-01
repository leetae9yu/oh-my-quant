from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from omq.data.sloos import CreditReading
from omq.strategies.sloos_credit import monthly_credit_warning

KST = ZoneInfo("Asia/Seoul")


def trading_closes(start: date, end: date) -> list[datetime]:
    """Make deterministic weekday US-close timestamps in Korean local time."""
    days = (end - start).days + 1
    return [
        datetime(day.year, day.month, day.day, 5, tzinfo=KST) + timedelta(days=1)
        for offset in range(days)
        if (day := start + timedelta(days=offset)).weekday() < 5
    ]


def test_credit_warning_is_unchanged_by_after_funding_crash() -> None:
    # Given: a published contraction and separate QQQ USD/KRW return streams.
    closes = trading_closes(date(1999, 4, 1), date(2000, 4, 30))
    usd = np.zeros(len(closes))
    krw = np.zeros(len(closes))
    published = [CreditReading(date(1999, 12, 1), "99:4", 9.1, -1.8, "Nov99")]
    baseline = monthly_credit_warning(
        closes, usd, krw, published, date(2000, 1, 1), date(2000, 1, 1),
    )
    later = krw.copy()
    later[closes.index(datetime(2000, 1, 4, 5, tzinfo=KST))] = -0.2

    # When: the first US close after January funding suffers a KRW loss.
    changed = monthly_credit_warning(
        closes, usd, later, published, date(2000, 1, 1), date(2000, 1, 1),
    )

    # Then: the earlier warning cannot read the crash, but the label can.
    assert changed["2000-01"].warning == baseline["2000-01"].warning
    assert changed["2000-01"].source == "Nov99"
    assert changed["2000-01"].loss_event is True
    assert baseline["2000-01"].loss_event is False


def test_same_day_release_proxy_is_visible_only_at_funding() -> None:
    # Given: one survey available on June 1 and a later conflicting survey.
    closes = trading_closes(date(2006, 1, 1), date(2007, 8, 1))
    returns = np.zeros(len(closes))
    readings = [
        CreditReading(date(2007, 6, 1), "2007:2", -3.7, -22.6, "May07"),
        CreditReading(date(2007, 7, 1), "2007:3", 30.0, -30.0, "June07"),
    ]

    # When: June's funding reads only releases conservatively available by 09:00 KST.
    months = monthly_credit_warning(
        closes, returns, returns, readings, date(2007, 6, 1), date(2007, 6, 1),
    )

    # Then: the future contraction cannot replace the May survey.
    assert months["2007-06"].source == "May07"
    assert months["2007-06"].warning is False


def test_credit_warning_rejects_missing_archival_history() -> None:
    # Given: only a survey with an availability date after the June decision.
    closes = trading_closes(date(2006, 1, 1), date(2007, 8, 1))
    returns = np.zeros(len(closes))
    readings = [CreditReading(date(2007, 7, 1), "2007:3", 30.0, -30.0, "June07")]

    # When/Then: unpublished quarter data cannot become a prior warning.
    with pytest.raises(ValueError, match="No published"):
        monthly_credit_warning(
            closes, returns, returns, readings, date(2007, 6, 1), date(2007, 6, 1),
        )


def test_revised_old_report_cannot_replace_a_newer_survey() -> None:
    # Given: a late webpage update to an old quarter and two reports sharing
    # a conservative available month; neither list nor update order is recency.
    closes = trading_closes(date(2006, 1, 1), date(2007, 8, 1))
    returns = np.zeros(len(closes))
    readings = [
        CreditReading(date(2007, 6, 1), "2007:2", 12.0, -20.0, "May07"),
        CreditReading(date(2007, 6, 1), "2007:1", 40.0, -30.0, "Jan07-revised"),
        CreditReading(date(2007, 5, 1), "2006:4", 20.0, -30.0, "Oct06"),
    ]

    # When: June funding evaluates what was already available.
    month = monthly_credit_warning(
        closes, returns, returns, readings, date(2007, 6, 1), date(2007, 6, 1),
    )["2007-06"]

    # Then: the latest dated survey quarter wins, not the array's last item.
    assert month.source == "May07"
