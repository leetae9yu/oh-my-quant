"""Observed-return reconciliation and fail-closed daily risk regressions."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from math import prod

import pytest
import pandas as pd

from omq.strategies.stock_daily_risk import (
    ACT, FRX, DailyStock, DelistingAction, IncompleteDailyData, krw_returns, risk,
    parse_actions, stock_path,
)
from omq.strategies.stock_selection import StockMonth


def _selected(month: date, *, frx: bool = False) -> tuple[StockMonth, ...]:
    ids = (FRX, *range(1, 10)) if frx else tuple(range(1, 11))
    return tuple(
        StockMonth(month, date(month.year, month.month - 1, 30), permno,
                   500 - i, 0.5 - i / 100, 0.1, 0.0, None, None, "7370")
        for i, permno in enumerate(ids)
    )


def test_monthly_reweight_resets_drifts_not_each_daily_weight() -> None:
    # Given: A doubles, then halves; all other stocks are flat and August reweights.
    july = (date(2025, 7, 1), date(2025, 7, 2))
    august = (date(2025, 8, 1), date(2025, 8, 4))
    selected = {
        (2025, 7): _selected(date(2025, 7, 31)),
        (2025, 8): _selected(date(2025, 8, 31)),
    }
    selected[(2025, 7)] = tuple(
        replace(row, forward_return=0.0) for row in selected[(2025, 7)]
    )
    observations = {
        (day, row.permno): DailyStock(
            1.0 if day == july[0] and row.permno == 1
            else -0.5 if day == july[1] and row.permno == 1
            else 0.0, 100, 100,
        )
        for day in (*july, *august) for row in selected[(day.year, day.month)]
    }

    # When: the strategy forms a daily investable wealth path.
    path = stock_path(selected, (*july, *august), observations)

    # Then: the first month's drift is passive and the next resets to ten equal dollars.
    assert path[july[0]] == pytest.approx(0.1)
    assert path[july[1]] == pytest.approx(-0.1 / 1.1)
    assert path[august[0]] == pytest.approx(0)
    assert prod(1 + value for value in path.values()) == pytest.approx(1.0)


def test_twenty_names_dilute_a_single_stock_gain_without_daily_reweight() -> None:
    # Given: nineteen stocks are flat and one doubles in a predeclared top-20.
    day = date(2025, 7, 1)
    ten = _selected(date(2025, 7, 31))
    selected = {
        (2025, 7): tuple(
            replace(row, forward_return=1.0 if row.permno == 1 else 0.0)
            for row in (*ten, *(replace(row, permno=row.permno + 10) for row in ten))
        )
    }
    observations = {
        (day, row.permno): DailyStock(
            1.0 if row.permno == 1 else 0.0, 200.0 if row.permno == 1 else 100.0,
            100.0,
        )
        for row in selected[(2025, 7)]
    }

    # When: the twenty-name portfolio compounds its first daily return.
    path = stock_path(selected, (day,), observations)

    # Then: the one winner contributes one twentieth, not one tenth.
    assert path[day] == pytest.approx(0.05)


def test_frx_cash_and_act_shares_remain_distinct_after_acquisition() -> None:
    # Given: FRX is acquired for cash and shares; ACT falls after July 1.
    first, last = date(2014, 7, 1), date(2014, 7, 31)
    selected = {(2014, 7): _selected(last, frx=True)}
    selected[(2014, 7)] = (
        replace(selected[(2014, 7)][0], forward_return=None),
        *selected[(2014, 7)][1:],
    )
    records = {
        (day, row.permno): DailyStock(0.0, 100, 100)
        for day in (first, last) for row in selected[(2014, 7)]
    }
    records[(first, FRX)] = DailyStock(
        0.011818, 0.0, 99.0, "NA", "Y", "D2",
    )
    records[(first, ACT)] = DailyStock(224 / 223.05 - 1, 224.0, 223.05)
    records[(last, ACT)] = DailyStock(214.26 / 224 - 1, 214.26, 224.0)

    # When: the action converts FRX into the observed ACT shares plus USD cash.
    path = stock_path(
        selected, (first, last), records,
        {(first, FRX): DelistingAction(25.67, ((ACT, 0.3326 * 224.0),))},
    )

    # Then: ACT's loss reduces only the share portion, not the $25.67 cash.
    expected = (25.67 + 0.3326 * 214.26) / 99
    assert prod(1 + value for value in path.values()) == pytest.approx(0.9 + 0.1 * expected)
    assert path[last] < 0


def test_absent_selected_session_fails_instead_of_dropping_a_loser() -> None:
    # Given: SPY traded, but one selected stock has no daily return.
    day = date(2025, 7, 1)
    selected = {(2025, 7): _selected(date(2025, 7, 31))}
    observations = {
        (day, row.permno): DailyStock(0.0, 100, 100)
        for row in selected[(2025, 7)] if row.permno != 1
    }

    # When/Then: missing selected data is a hard failure, not survivor weighting.
    with pytest.raises(IncompleteDailyData, match="missing selected daily session permno=1"):
        stock_path(selected, (day,), observations)


def test_daily_monthly_reconciliation_detects_incomplete_return() -> None:
    # Given: one stock's observed daily path misses the monthly CRSP total.
    day = date(2025, 7, 1)
    selected = {(2025, 7): _selected(date(2025, 7, 31))}
    observations = {
        (day, row.permno): DailyStock(0.0, 100, 100)
        for row in selected[(2025, 7)]
    }
    selected[(2025, 7)] = (
        replace(selected[(2025, 7)][0], forward_return=0.05),
        *selected[(2025, 7)][1:],
    )

    # When/Then: a false daily risk candidate cannot survive monthly validation.
    with pytest.raises(IncompleteDailyData, match="daily/monthly CRSP mismatch"):
        stock_path(selected, (day,), observations)


def test_unknown_delisting_fails_on_action_date_even_with_daily_return() -> None:
    # Given: CRSP includes the final return but does not identify post-action holdings.
    day = date(2000, 2, 7)
    selected = {(2000, 2): _selected(date(2000, 2, 29))}
    observations = {
        (day, row.permno): DailyStock(0.0, 100, 100)
        for row in selected[(2000, 2)]
    }
    observations[(day, 1)] = DailyStock(-0.039016, 0.0, 390.375, "NA", "Y")

    # When/Then: do not assume an unidentified successor consideration is cash.
    with pytest.raises(IncompleteDailyData, match="delisted; daily payout and successor/cash"):
        stock_path(selected, (day,), observations)


def test_frx_july_payout_does_not_enter_june_daily_wealth() -> None:
    # Given: CRSP labels June's monthly return with the following July merger.
    day = date(2014, 6, 30)
    chosen = tuple(
        replace(
            row, forward_return=0.056869, return_flag="DE", delist_flag="A",
        ) if row.permno == FRX else row
        for row in _selected(day, frx=True)
    )
    observations = {
        (day, row.permno): DailyStock(0.0, 100.0, 100.0)
        for row in chosen if row.permno != FRX
    }
    observations[(day, FRX)] = DailyStock(99 / 94.78 - 1, 99.0, 94.78)

    # When: June is valued at its last traded close, before the merger.
    path = stock_path({(2014, 6): chosen}, (day,), observations)

    # Then: only the June price gain enters the holding, not the July proceeds.
    assert path[day] == pytest.approx((99 / 94.78 - 1) / 10)


def test_cash_acquisition_remains_cash_after_final_trading_day() -> None:
    # Given: one selected stock is bought for cash on the first of two sessions.
    first, last = date(2025, 7, 1), date(2025, 7, 2)
    chosen = tuple(replace(row, forward_return=0.01 if row.permno == 1 else 0.0)
                   for row in _selected(date(2025, 7, 31)))
    observations = {
        (day, row.permno): DailyStock(0.0, 100.0, 100.0)
        for day in (first, last) for row in chosen if row.permno != 1
    }
    observations[(first, 1)] = DailyStock(0.01, 0.0, 100.0, "NA", "Y", "D1")
    action = {(first, 1): DelistingAction(101.0, ())}

    # When: the final payment is valued, then left uninvested for the month.
    path = stock_path({(2025, 7): chosen}, (first, last), observations, action)

    # Then: its CRSP return is included once, with no fabricated later price.
    assert path[first] == pytest.approx(0.001)
    assert path[last] == pytest.approx(0.0)


def test_two_successors_remain_distinct_from_merger_cash() -> None:
    # Given: two successor stocks receive separately reported economic values.
    first, last = date(2025, 7, 1), date(2025, 7, 2)
    selected = {(2025, 7): _selected(date(2025, 7, 31))}
    observations = {
        (day, row.permno): DailyStock(0.0, 100.0, 100.0)
        for day in (first, last) for row in selected[(2025, 7)] if row.permno != 1
    }
    observations[(first, 1)] = DailyStock(0.0, 0.0, 100.0, "NA", "Y", "D2")
    observations[(first, 21)] = DailyStock(0.0, 80.0, 80.0)
    observations[(first, 22)] = DailyStock(0.0, 60.0, 60.0)
    observations[(last, 21)] = DailyStock(-0.1, 72.0, 80.0)
    observations[(last, 22)] = DailyStock(0.1, 66.0, 60.0)
    action = {(first, 1): DelistingAction(20.0, ((21, 50.0), (22, 30.0)))}

    # When: the stock consideration is priced on the event and each later close.
    path = stock_path(selected, (first, last), observations, action)

    # Then: the $20 cash is fixed; the two stock portions finish at $45 and $33.
    assert path[first] == pytest.approx(0.0)
    assert path[last] == pytest.approx(-0.002)


def test_announced_sprint_exchange_survives_next_day_first_listing() -> None:
    # Given: the 0.26174408 exchange ratio was announced before the merger.
    merger, listing, later = date(2013, 7, 11), date(2013, 7, 12), date(2013, 7, 15)
    chosen = tuple(
        replace(row, permno=39087, forward_return=0.021714)
        if row.permno == 1 else row for row in _selected(date(2013, 7, 31))
    )
    observations = {
        (day, row.permno): DailyStock(0.0, 100.0, 100.0)
        for day in (merger, listing, later) for row in chosen if row.permno != 39087
    }
    observations[(merger, 39087)] = DailyStock(
        0.021714, 0.0, 7.18, "NA", "Y", "D2",
    )
    observations[(listing, 14040)] = DailyStock(None, 6.45, None, "NS", "N")
    observations[(later, 14040)] = DailyStock(0.041861, 6.72, 6.45, "NA", "N")

    # When: the known stock entitlement first receives a tradable quote.
    path = stock_path(
        {(2013, 7): chosen}, (merger, listing, later), observations,
        {(merger, 39087): DelistingAction(5.647658, ((14040, 1.688249),))},
    )

    # Then: it cannot be silently held as cash or dropped at the new listing.
    expected = 0.9 + 0.1 * (5.647658 + 0.26174408 * 6.72) / 7.18
    assert prod(1 + value for value in path.values()) == pytest.approx(expected)
    assert abs(path[listing]) < 1e-6


def test_merger_without_successor_quote_fails_closed() -> None:
    # Given: a stock exchange is documented but its successor close is absent.
    day = date(2025, 7, 1)
    selected = {(2025, 7): _selected(date(2025, 7, 31))}
    observations = {
        (day, row.permno): DailyStock(0.0, 100.0, 100.0)
        for row in selected[(2025, 7)] if row.permno != 1
    }
    observations[(day, 1)] = DailyStock(0.0, 0.0, 100.0, "NA", "Y", "D2")

    # When/Then: a missing successor cannot be silently converted to cash.
    with pytest.raises(IncompleteDailyData):
        stock_path(
            selected, (day,), observations,
            {(day, 1): DelistingAction(20.0, ((21, 80.0),))},
        )


def test_cash_and_stock_actions_parse_dataframe_null_successor() -> None:
    # Given: pandas represents the cash rows' absent integer successor as NaN.
    frame = pd.DataFrame(
        [
            (date(2008, 11, 4), 20694, "CASH", 73.5, "CP", 73.5, None),
            (date(2014, 7, 1), FRX, "CST", 100.17, "CP", 25.67, None),
            (date(2014, 7, 1), FRX, "CST", 100.17, "SP", 74.5, ACT),
        ],
        columns=["day", "permno", "kind", "total", "payout", "amount", "successor"],
    )

    # When: actual CRSP event rows cross the DataFrame boundary.
    actions = parse_actions(frame.itertuples(index=False, name=None))

    # Then: cash has no successor and the stock share remains separate.
    assert actions == {
        (date(2008, 11, 4), 20694): DelistingAction(73.5, ()),
        (date(2014, 7, 1), FRX): DelistingAction(25.67, ((ACT, 74.5),)),
    }


def test_fx_uses_prior_quotation_and_rejects_future_only_fx() -> None:
    # Given: the same-day quote jumps after the US session; prior dated FX is stable.
    first, second = date(2025, 7, 2), date(2025, 7, 3)
    fx = {
        date(2025, 6, 30): 1000.0, date(2025, 7, 1): 1000.0,
        first: 2000.0, second: 3000.0,
    }
    usd = {first: 0.1, second: 0.0}
    spy = {first: 0.0, second: -0.1}

    # When: both sleeves use the same prior-date, at-most-forward-filled quote.
    stocks, benchmark = krw_returns(usd, spy, fx, date(2025, 7, 1))

    # Then: today's 2000 quote cannot move today's wealth; it enters tomorrow.
    assert stocks == {first: pytest.approx(0.1), second: pytest.approx(1.0)}
    assert benchmark == {first: pytest.approx(0.0), second: pytest.approx(0.8)}
    with pytest.raises(IncompleteDailyData, match="missing pre-cohort FX anchor"):
        krw_returns(usd, spy, {first: 2000.0}, date(2025, 7, 1))


def test_risk_uses_daily_sample_tail_and_peak_drawdown() -> None:
    # Given: four observed KRW returns with one sharp loss.
    returns = {date(2025, 7, i): value for i, value in enumerate(
        (0.1, -0.5, 0.0, 0.2), start=1,
    )}

    # When: gross KRW risk is measured on its full session path.
    result = risk(returns)

    # Then: worst 5% means the single worst observed day, and MDD starts at peak.
    assert result.cvar95 == pytest.approx(-0.5)
    assert result.mdd == pytest.approx(-0.5)
    assert result.terminal == pytest.approx(0.66)
