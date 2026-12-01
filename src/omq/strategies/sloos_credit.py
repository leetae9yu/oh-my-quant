"""Point-in-time bank-credit contraction versus future QQQ KRW drawdown."""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from omq.data.sloos import CreditReading

KST = ZoneInfo("Asia/Seoul")


@dataclass(frozen=True, slots=True)
class CreditMonth:
    funding: datetime
    source: str
    warning: bool
    price_trend: bool | None
    loss_event: bool | None
    label_end: datetime | None


def _survey_order(reading: CreditReading) -> tuple[int, int, date, str]:
    year_text, quarter_text = reading.quarter.split(":")
    year = int(year_text)
    if year < 100:
        year += 1900 if year >= 90 else 2000
    return year, int(quarter_text), reading.available, reading.source


def monthly_credit_warning(
    closes: list[datetime],
    usd_returns: np.ndarray,
    krw_returns: np.ndarray,
    readings: list[CreditReading],
    first_month: date,
    last_month: date,
) -> dict[str, CreditMonth]:
    """Use the latest archived publication before funding, label next 63 closes."""
    if (
        not closes or len(closes) != len(usd_returns) or len(closes) != len(krw_returns)
        or any(previous >= current for previous, current in zip(closes, closes[1:]))
        or not np.isfinite(usd_returns).all() or not np.isfinite(krw_returns).all()
    ):
        raise ValueError("Incomplete or unsorted matched QQQ USD/KRW closes")
    if not readings:
        raise ValueError("No archived quarterly survey releases")
    months: dict[str, CreditMonth] = {}
    month = first_month.replace(day=1)
    through = last_month.replace(day=1)
    while month <= through:
        business_day = month
        while business_day.weekday() >= 5:
            business_day += timedelta(days=1)
        funding = datetime.combine(business_day, time(9), tzinfo=KST)
        available = [
            reading for reading in readings
            if datetime.combine(reading.available, time(0), tzinfo=KST) < funding
        ]
        if not available:
            raise ValueError(f"No published bank-loan survey before {funding}")
        # Corrections can give older survey pages the same or a later Last
        # Update than newer reports. Never replace a newer quarter with one.
        current = max(available, key=_survey_order)
        buy = bisect_right(closes, funding)
        trend = (
            bool(np.prod(1 + usd_returns[buy - 200:buy]) < 1)
            if buy >= 200 else None
        )
        event: bool | None = None
        label_end: datetime | None = None
        if buy + 63 <= len(closes):
            wealth = np.r_[1.0, np.cumprod(1 + krw_returns[buy:buy + 63])]
            event = bool(np.min(wealth / np.maximum.accumulate(wealth) - 1) <= -0.15)
            label_end = closes[buy + 62]
        months[f"{month:%Y-%m}"] = CreditMonth(
            funding, current.source, current.contraction, trend, event, label_end,
        )
        month = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
    return months
