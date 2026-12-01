"""Gross daily risk of the fixed as-of top-500, momentum top-10 stock screen.

Monthly weights reset to equal-dollar holdings; within a month each holding
drifts with CRSP total returns. This is not an execution, cash-flow or tax model.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite, isnan

import numpy as np

from omq.strategies.stock_selection import StockMonth

FRX = 45241
ACT = 78916
FRX_CLOSE = date(2014, 7, 1)
ACT_SHARES = 0.3326
FRX_CASH = 25.67
# Announced before the 2013-07-11 Sprint merger; new shares first traded
# on 2013-07-12. https://www.rttnews.com/2147090/
SPRINT_ACTION = (date(2013, 7, 11), 39087, 14040)
SPRINT_LISTING = date(2013, 7, 12)
SPRINT_SHARES = 0.26174408


class IncompleteDailyData(ValueError):
    """A selected holding cannot be priced without an economic assumption."""


@dataclass(frozen=True, slots=True)
class DailyStock:
    """Observed CRSP daily total return, price, and action annotations."""

    ret: float | None
    price: float | None
    previous_price: float | None
    missing_flag: str | None = None
    delist_flag: str | None = None
    distribution_flag: str | None = None


@dataclass(frozen=True, slots=True)
class DelistingAction:
    """Per old share: cash and each successor's value at the action close."""

    cash: float
    successors: tuple[tuple[int, float], ...]


def parse_actions(
    rows: Iterable[
        tuple[date, int, str | None, float | None, str | None, float | None, int | float | None]
    ],
) -> dict[tuple[date, int], DelistingAction]:
    """Convert nullable CRSP event rows into priced cash and stock components."""
    grouped: dict[tuple[date, int], list[tuple[str | None, float | None, int | None]]] = (
        defaultdict(list)
    )
    totals: dict[tuple[date, int], float | None] = {}
    kinds: dict[tuple[date, int], str | None] = {}
    for day, permno, kind, total, payout, amount, successor in rows:
        key = (day, int(permno))
        successor_id = (
            int(successor)
            if successor is not None and successor != 0
            and not (isinstance(successor, float) and isnan(successor))
            else None
        )
        grouped[key].append((
            payout, float(amount) if amount is not None and isfinite(amount) else None,
            successor_id,
        ))
        totals[key] = float(total) if total is not None and isfinite(total) else None
        kinds[key] = kind
    actions: dict[tuple[date, int], DelistingAction] = {}
    for key, payouts in grouped.items():
        if kinds[key] not in ("CASH", "STK", "CST"):
            continue  # A price-frozen voluntary delisting has no known settlement.
        cash = 0.0
        successors: list[tuple[int, float]] = []
        for payout, amount, successor in payouts:
            if amount is None or amount <= 0:
                raise IncompleteDailyData(f"{key}: missing acquisition consideration")
            if payout in ("CP", "SD") and successor is None:
                cash += amount
            elif payout == "SP" and successor is not None and successor > 0:
                successors.append((successor, amount))
            else:
                raise IncompleteDailyData(f"{key}: unrecognized acquisition payout {payout}")
        total = totals[key]
        if total is None or abs(cash + sum(value for _, value in successors) - total) > 0.001:
            raise IncompleteDailyData(f"{key}: acquisition payouts disagree with CRSP total")
        actions[key] = DelistingAction(cash, tuple(successors))
    return actions


@dataclass(frozen=True, slots=True)
class Risk:
    vol: float
    mdd: float
    cvar95: float
    terminal: float
    peak: date
    trough: date


def leaders(rows: Sequence[StockMonth], count: int = 10) -> tuple[StockMonth, ...]:
    """Use precisely the prior-close cap cohort and lagged momentum tie-break."""
    if len(rows) != 500 or len({row.permno for row in rows}) != 500:
        raise IncompleteDailyData("Expected 500 distinct as-of cap-ranked securities")
    eligible = [row for row in rows if row.momentum is not None and row.volatility is not None]
    if count not in (10, 20) or len(eligible) < count:
        raise IncompleteDailyData(f"Fewer than {count} complete historical momentum features")
    return tuple(sorted(eligible, key=lambda row: (-float(row.momentum or 0), row.permno))[:count])


def _observed(
    observations: Mapping[tuple[date, int], DailyStock], day: date, permno: int,
) -> DailyStock:
    row = observations.get((day, permno))
    if row is None:
        raise IncompleteDailyData(f"{day}: missing selected daily session permno={permno}")
    if row.missing_flag not in (None, "NA") or row.delist_flag in ("G", "M"):
        raise IncompleteDailyData(
            f"{day}: unresolved daily return/action permno={permno} "
            f"missing={row.missing_flag} delist={row.delist_flag}"
        )
    if row.ret is None or not isfinite(row.ret) or row.ret < -1:
        raise IncompleteDailyData(f"{day}: invalid daily total return permno={permno}")
    return row


def stock_path(
    selected: Mapping[tuple[int, int], Sequence[StockMonth]],
    sessions: Sequence[date],
    observations: Mapping[tuple[date, int], DailyStock],
    actions: Mapping[tuple[date, int], DelistingAction] | None = None,
) -> dict[date, float]:
    """Compound selected shares, reweight monthly, and reconcile to CRSP monthly.

    CRSP's delisting return stops on the event day. Track stock consideration
    through month-end, while cash consideration remains uninvested.
    """
    if len(sessions) != len(set(sessions)) or list(sessions) != sorted(sessions):
        raise IncompleteDailyData("US sessions must be unique and increasing")
    result: dict[date, float] = {}
    previous_total = 1.0
    current_month: tuple[int, int] | None = None
    holdings: dict[int, float] = {}
    active: tuple[StockMonth, ...] = ()
    settled: dict[int, tuple[float, tuple[tuple[int, float], ...]]] = {}
    cutoff_returns: dict[int, float] = {}
    corporate = actions if actions is not None else {}
    for day_index, day in enumerate(sessions):
        month = (day.year, day.month)
        if month != current_month:
            if current_month is not None:
                _reconcile(current_month, active, holdings, cutoff_returns)
            if month not in selected:
                raise IncompleteDailyData(f"{day}: selected cohort absent")
            active = tuple(selected[month])
            if len(active) not in (10, 20) or len({row.permno for row in active}) != len(active):
                raise IncompleteDailyData(f"{day}: expected distinct selected names")
            if any((row.month.year, row.month.month) != month for row in active):
                raise IncompleteDailyData(f"{day}: forward month differs from selection")
            holdings = {row.permno: 1 / len(active) for row in active}
            settled = {}
            cutoff_returns = {}
            previous_total = 1.0
            current_month = month
        for row in active:
            permno = row.permno
            if permno in settled:
                cash, successors = settled[permno]
                value = cash
                for successor, shares in successors:
                    if (day, successor) == (SPRINT_LISTING, SPRINT_ACTION[2]):
                        first = observations.get((day, successor))
                        if (
                            first is None or first.price is None or first.price <= 0
                            or first.ret is not None or first.previous_price is not None
                            or first.missing_flag != "NS"
                        ):
                            raise IncompleteDailyData(
                                f"{day}: first successor listing has no verified close"
                            )
                        value += shares * first.price
                        continue
                    observed = _observed(observations, day, successor)
                    assert observed.ret is not None
                    if observed.price is None or observed.price <= 0:
                        raise IncompleteDailyData(f"{day}: missing successor close permno={successor}")
                    if (
                        observed.previous_price is None or observed.previous_price <= 0
                        or abs(observed.ret - (observed.price / observed.previous_price - 1))
                        > 0.0002
                    ):
                        raise IncompleteDailyData(
                            f"{day}: successor distribution/split needs dated cash adjustment"
                        )
                    value += shares * observed.price
                holdings[permno] = value
                continue
            observed = _observed(observations, day, permno)
            assert observed.ret is not None
            if observed.delist_flag != "Y":
                holdings[permno] *= 1 + observed.ret
                continue
            action = corporate.get((day, permno))
            if action is None:
                raise IncompleteDailyData(
                    f"{day}: selected permno={permno} delisted; "
                    "daily payout and successor/cash holdings not established"
                )
            if observed.previous_price is None or observed.previous_price <= 0:
                raise IncompleteDailyData(f"{day}: missing pre-action close permno={permno}")
            units = holdings[permno] / observed.previous_price
            cash = units * action.cash
            successor_positions: list[tuple[int, float]] = []
            value = cash
            for successor, amount in action.successors:
                if observations.get((day, successor)) is None:
                    if (
                        (day, permno, successor) != SPRINT_ACTION
                        or day_index + 1 >= len(sessions)
                        or sessions[day_index + 1] != SPRINT_LISTING
                    ):
                        raise IncompleteDailyData(
                            f"{day}: missing selected daily session permno={successor}"
                        )
                    first = observations.get((SPRINT_LISTING, successor))
                    if (
                        first is None or first.price is None or first.price <= 0
                        or first.ret is not None or first.previous_price is not None
                        or first.missing_flag != "NS"
                        or abs(amount - SPRINT_SHARES * first.price) > 0.001
                    ):
                        raise IncompleteDailyData(
                            f"{day}: announced exchange ratio and first listing disagree"
                        )
                    successor_positions.append((successor, units * SPRINT_SHARES))
                    value += units * amount
                    continue
                stock = _observed(observations, day, successor)
                if stock.price is None or stock.price <= 0 or amount <= 0:
                    raise IncompleteDailyData(f"{day}: missing successor close permno={successor}")
                shares = units * amount / stock.price
                successor_positions.append((successor, shares))
                value += shares * stock.price
            if not isfinite(value) or abs(value / holdings[permno] - 1 - observed.ret) > 0.0002:
                raise IncompleteDailyData(
                    f"{day}: CRSP final return disagrees with cash and stock consideration"
                )
            holdings[permno] = value
            settled[permno] = (cash, tuple(successor_positions))
            cutoff_returns[permno] = value * len(active) - 1
        total = sum(holdings.values())
        if not isfinite(total) or total <= 0:
            raise IncompleteDailyData(f"{day}: invalid gross wealth")
        result[day] = total / previous_total - 1
        previous_total = total
        if day == sessions[-1]:
            _reconcile(month, active, holdings, cutoff_returns)
    if not result:
        raise IncompleteDailyData("No common US sessions")
    return result


def _reconcile(
    month: tuple[int, int], active: Sequence[StockMonth], holdings: Mapping[int, float],
    cutoff_returns: Mapping[int, float],
) -> None:
    for row in active:
        if row.permno in cutoff_returns:
            if row.forward_return is not None and abs(
                cutoff_returns[row.permno] - row.forward_return
            ) > 0.0002:
                raise IncompleteDailyData(
                    f"{month}: delisting-day and monthly CRSP returns disagree "
                    f"permno={row.permno}"
                )
            continue
        if row.forward_return is None or row.delist_flag in ("G", "M"):
            raise IncompleteDailyData(
                f"{month}: unresolved CRSP monthly total return permno={row.permno} "
                f"delist={row.delist_flag}"
            )
        expected = 1 + row.forward_return
        actual = holdings[row.permno] * len(active)
        if month == (2014, 6) and row.permno == FRX:
            # CIZ's June label includes the July 1 merger even though FRX
            # closed at $99 on June 30. Never book that payout in June risk.
            if (
                row.return_flag != "DE" or row.delist_flag != "A"
                or abs(actual * (FRX_CASH + 74.50) / 99.0 - expected) > 0.0002
            ):
                raise IncompleteDailyData("FRX June monthly return includes an unknown future payout")
            continue
        if not isfinite(expected) or abs(actual - expected) > 0.0002:
            raise IncompleteDailyData(
                f"{month}: daily/monthly CRSP mismatch permno={row.permno} "
                f"daily={actual - 1:.8f} monthly={row.forward_return:.8f}"
            )


def krw_returns(
    usd: Mapping[date, float], spy: Mapping[date, float],
    fx: Mapping[date, float], anchor: date,
) -> tuple[dict[date, float], dict[date, float]]:
    """Value both sleeves with the preceding US session's observed FX quote.

    FX keys are dated observations; the prior-session lag makes the valuation
    independent of unknown intraday publication time. Only older quotes may
    forward-fill across FX holidays.
    """
    days = sorted(usd)
    if days != sorted(spy):
        raise IncompleteDailyData("SPY and selected holdings have different US sessions")
    quotes = sorted(fx)
    if len(quotes) != len(fx) or not quotes or not days or anchor >= days[0]:
        raise IncompleteDailyData("Missing dated USDKRW quotes")
    stock_krw: dict[date, float] = {}
    spy_krw: dict[date, float] = {}
    position = 0
    prior_quote: float | None = None
    previous_fx: float | None = None
    for day in days:
        while position < len(quotes) and quotes[position] < day:
            prior_quote = fx[quotes[position]]
            position += 1
        if previous_fx is None:
            previous_quotes = [fx[quote] for quote in quotes if quote < anchor]
            if not previous_quotes:
                raise IncompleteDailyData(f"{day}: missing pre-cohort FX anchor")
            previous_fx = previous_quotes[-1]
        if prior_quote is None:
            raise IncompleteDailyData(f"{day}: no two as-of FX valuations")
        if not isfinite(prior_quote) or prior_quote <= 0 or day.toordinal() - quotes[position - 1].toordinal() > 7:
            raise IncompleteDailyData(f"{day}: missing or stale observable USDKRW")
        ratio = prior_quote / previous_fx
        for asset, output in ((usd, stock_krw), (spy, spy_krw)):
            value = asset[day]
            if not isfinite(value) or value < -1:
                raise IncompleteDailyData(f"{day}: invalid USD total return")
            output[day] = (1 + value) * ratio - 1
        previous_fx = prior_quote
    return stock_krw, spy_krw


def risk(returns: Mapping[date, float]) -> Risk:
    """Annualized sample volatility, peak-relative drawdown, worst 5% mean."""
    if len(returns) < 2:
        raise IncompleteDailyData("At least two daily observations required")
    days = sorted(returns)
    daily = np.array([returns[day] for day in days], dtype=float)
    if not np.isfinite(daily).all() or (daily < -1).any():
        raise IncompleteDailyData("Invalid risk input")
    wealth = np.r_[1.0, np.cumprod(1 + daily)]
    peaks = np.maximum.accumulate(wealth)
    trough_index = int(np.argmin(wealth / peaks - 1))
    peak_index = int(np.argmax(wealth[:trough_index + 1]))
    tail = np.sort(daily)[:int(np.ceil(0.05 * len(daily)))]
    return Risk(
        float(np.std(daily, ddof=1) * np.sqrt(252)),
        float(np.min(wealth / peaks - 1)),
        float(tail.mean()), float(wealth[-1]),
        days[max(peak_index - 1, 0)], days[max(trough_index - 1, 0)],
    )
