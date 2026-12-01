import sys
from pathlib import Path

import pandas as pd
import pytest

from omq.data.panel import kst_closes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import check_xle_crash_hedge as hedge


def test_xle_validation_requires_complete_sessions_and_payment_dates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two observed sessions, with a dated ordinary distribution on the second.
    days = pd.DatetimeIndex(["2000-01-03", "2000-01-04"])
    monkeypatch.setattr(hedge, "price", pd.DataFrame(index=kst_closes(days)))
    daily = pd.DataFrame({
        "permno": [hedge.XLE_PERMNO] * 2, "ticker": ["XLE"] * 2,
        "date": days, "ret": [0.0, 0.0], "retx": [0.0, -0.01],
        "prc": [100.0, 99.0], "div": [0.0, 1.0],
    })
    payouts = pd.DataFrame({
        "permno": [hedge.XLE_PERMNO], "ex_date": [days[1]],
        "pay_date": [pd.Timestamp("2000-01-07")], "amount": [1.0],
    })

    # When: the complete records are validated.
    hedge.validate_xle(daily, payouts)

    # Then: neither a missing required session nor an undated payment is accepted.
    with pytest.raises(ValueError, match="missing 1 required"):
        hedge.validate_xle(daily.iloc[:1], payouts)
    with pytest.raises(ValueError, match="payment date"):
        hedge.validate_xle(daily, payouts.assign(pay_date=pd.Series([pd.NaT])))


def test_hedge_gate_rejects_a_negative_xle_window_even_with_two_gld_wins() -> None:
    # Given: exactly 40 sessions in each window; the two worst XLK sessions
    # carry specified paired outcomes, while all other XLK returns are zero.
    rows: list[tuple[pd.Timestamp, float, float, float, float]] = []
    for window, (_, start, _) in enumerate(hedge.WINDOWS):
        days = pd.bdate_range(start, periods=40)
        for day in days:
            rows.append((day, 0.0, 0.0, 0.0, 0.0))
        rows[-40] = (days[0], -0.20, 0.02 if window != 1 else -0.02, -0.01, 0.001)
        rows[-39] = (days[1], -0.10, 0.02 if window != 1 else -0.02, -0.01, 0.001)
    frame = pd.DataFrame(
        rows, columns=["date", "XLK", "XLE", "GLD", "BIL"],
    ).set_index("date")
    frame.index = kst_closes(pd.DatetimeIndex(frame.index))

    # When: each window selects its bottom ceil(5%) XLK sessions.
    scores, passed = hedge.hedge_scores(frame)

    # Then: the middle window rejects universality despite two GLD wins.
    assert [row[1] for row in scores] == [2, 2, 2]
    assert [row[3] for row in scores] == pytest.approx([0.02, -0.02, 0.02])
    assert scores[0][6] == "2000-01-03,2000-01-04"
    assert passed is False


def test_hedge_gate_needs_strict_gld_improvement_in_two_windows() -> None:
    # Given: all paired XLE means are nonnegative, but only one beats GLD.
    rows: list[tuple[pd.Timestamp, float, float, float, float]] = []
    for window, (_, start, _) in enumerate(hedge.WINDOWS):
        days = pd.bdate_range(start, periods=20)
        for day in days:
            rows.append((day, 0.0, 0.0, 0.0, 0.0))
        rows[-20] = (days[0], -0.1, 0.01, 0.0 if window == 0 else 0.01, 0.0)
    frame = pd.DataFrame(
        rows, columns=["date", "XLK", "XLE", "GLD", "BIL"],
    ).set_index("date")
    frame.index = kst_closes(pd.DatetimeIndex(frame.index))

    # When
    scores, passed = hedge.hedge_scores(frame)

    # Then: equality to GLD is not an improvement.
    assert [row[1] for row in scores] == [1, 1, 1]
    assert passed is False


def test_hedge_gate_passes_only_all_nonnegative_with_two_gld_wins() -> None:
    # Given: 20 sessions per window, each with one distinct worst XLK day.
    rows: list[tuple[pd.Timestamp, float, float, float, float]] = []
    for window, (_, start, _) in enumerate(hedge.WINDOWS):
        days = pd.bdate_range(start, periods=20)
        for day in days:
            rows.append((day, 0.0, 0.0, 0.0, 0.0))
        rows[-20] = (days[0], -0.1, 0.01, 0.0 if window < 2 else 0.02, 0.001)
    frame = pd.DataFrame(
        rows, columns=["date", "XLK", "XLE", "GLD", "BIL"],
    ).set_index("date")
    frame.index = kst_closes(pd.DatetimeIndex(frame.index))

    # When: the exactly predeclared gate is computed.
    _, passed = hedge.hedge_scores(frame)

    # Then: the threshold combination permits only subsequent fixed-strategy work.
    assert passed is True
