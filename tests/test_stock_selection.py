"""Point-in-time and complete-cohort regression tests for the raw return gate."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import pytest

from omq.strategies.stock_selection import StockMonth, mature_training, score_month, top500


def stock(
    permno: int,
    *,
    cap: float = 100.0,
    ret: float | None = 0.01,
    month: date = date(2000, 1, 31),
    flag: str | None = None,
) -> StockMonth:
    previous_close = date(month.year, month.month, 1) - timedelta(days=1)
    return StockMonth(
        month, previous_close, permno, cap, 0.2, 0.04, ret,
        "DE" if flag else "CR", flag, "7370",
    )


def test_top500_is_fixed_before_forward_winner_appears() -> None:
    # Given: the 501st cap-ranked name has an extraordinary future gain.
    rows = [stock(i, cap=float(1001 - i)) for i in range(1, 501)]
    rows.append(stock(501, cap=1.0, ret=20.0))
    rows.append(stock(502, cap=1_000_000, ret=20.0, month=date(2000, 2, 29)))

    # When: the cohort is formed at the completed prior close.
    selected = top500(date(1999, 12, 31), rows)

    # Then: a future winner cannot change the membership.
    assert len(selected) == 500
    assert 501 not in {s.permno for s in selected}
    assert 502 not in {s.permno for s in selected}


def test_last_trading_close_before_calendar_month_end_is_eligible() -> None:
    # Given: the exchange closes on December 30, but December 31 is a holiday.
    rows = [stock(i) for i in range(1, 501)]
    rows = [
        StockMonth(
            row.month, date(1999, 12, 30), row.permno, row.cap,
            row.momentum, row.volatility, row.forward_return,
            row.return_flag, row.delist_flag, row.sic,
        )
        for row in rows
    ]

    # When: the next month's candidates are fixed on the prior completed close.
    selected = top500(date(1999, 12, 31), rows)

    # Then: a calendar holiday does not remove all investable stocks.
    assert len(selected) == 500


@pytest.mark.parametrize("return_value,delist_flag", [(None, None), (0.2, "G")])
def test_missing_or_excluded_delist_cannot_vanish_from_scored_cohort(
    return_value: float | None, delist_flag: str | None
) -> None:
    # Given: the highest-cap stock is missing a forward outcome or payout.
    rows = [stock(i) for i in range(1, 500)]
    rows.append(stock(500, cap=1000, ret=return_value, flag=delist_flag))
    rows.append(stock(501, cap=1.0, ret=5.0))

    # When/Then: never silently replace it with the future winner.
    with pytest.raises(ValueError, match="1 of 500 forward outcomes"):
        score_month(date(1999, 12, 31), rows, None)


def test_included_delist_is_scored_as_an_observed_return() -> None:
    # Given: a high-cap held stock delists with return included.
    rows = [stock(i, ret=0.0) for i in range(1, 500)]
    rows.append(stock(500, cap=1000, ret=-0.9, flag="A"))
    rows.append(stock(501, cap=1.0, ret=20.0))

    # When: the fixed prior-close cohort is scored.
    scored = score_month(date(1999, 12, 31), rows, None)

    # Then: its loss remains in the equal-weight benchmark.
    assert scored.benchmark == pytest.approx(-0.9 / 500)


def test_missing_selected_merger_stays_in_conservative_return_bound() -> None:
    # Given: the top momentum candidate has an unknown successor payout.
    rows = [stock(i, ret=0.0) for i in range(1, 500)]
    rows.append(replace(stock(500, cap=1000, ret=None), momentum=0.3))
    rows.append(stock(501, cap=1.0, ret=20.0))

    # When: the research screen applies the 100% stock-loss floor.
    scored = score_month(date(1999, 12, 31), rows, None, floor_missing=True)

    # Then: the unknown holding is retained as a loss, not replaced by a winner.
    assert scored.momentum == pytest.approx(-0.1)
    assert scored.benchmark == pytest.approx(-1 / 500)
    assert scored.bounded_cohort == scored.bounded_momentum == 1


def test_annual_fit_uses_only_five_mature_calendar_years() -> None:
    # Given: 60 completed prior month labels and an extreme future-month winner.
    rows = [
        stock(
            1, month=date(year, month, 28),
            ret=0.01,
        )
        for year in range(1995, 2000) for month in range(1, 13)
    ]
    rows.append(stock(2, month=date(2000, 1, 31), ret=100.0))

    # When: the January 2000 refit forms its training labels.
    features, labels = mature_training(rows, date(2000, 1, 1))

    # Then: the current/future outcome cannot enter the model.
    assert features.shape == (60, 3)
    assert labels.tolist() == [0.01] * 60
