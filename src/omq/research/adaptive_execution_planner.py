"""P22 frozen-mark planning with the actual NativeBook accounting primitives."""

from copy import deepcopy
from dataclasses import dataclass
from bisect import bisect_right
from itertools import product

import numpy as np
import pandas as pd

from omq.engine.native_accounting import NativeBook
from omq.engine.native_decisions import NativeDecision, NativePlan, NativeSnapshot
from omq.engine.native_ledger import _cash_targets
from omq.engine.portfolio_dca import PortfolioMarket, _US_BUSINESS_DAY
from omq.data.panel import kst_closes
from omq.research.adaptive_execution_book import SaleBasisHistory, shadow_book
from omq.research.adaptive_execution_common import decision_dates, funding_dates
from omq.research.adaptive_math import AdaptiveNumericalError, feasibility_guard
from omq.research.adaptive_types import ASSETS, GROWTH, AdaptiveMarketBundle, Array


@dataclass(slots=True)
class PlannerPrefix:
    """One first-stage account branch, before the second decision mutates it."""

    book: NativeBook
    active: NativeDecision
    target: Array
    protected: float
    route_pending: bool
    tracking: float
    first_action: NativeDecision

    def fork(self) -> "PlannerPrefix":
        # NativeDecision's frozen MappingProxy is intentionally not deepcopyable.
        return PlannerPrefix(
            deepcopy(self.book), self.active, self.target.copy(), self.protected,
            self.route_pending, self.tracking, self.first_action,
        )


def frozen_market(bundle: AdaptiveMarketBundle, snapshot: NativeSnapshot) -> PortfolioMarket:
    """Only calendar dates extend past now; future marks never enter this book.

    Beyond the source's final close use the native executor's existing forward
    settlement calendar. The current source ends December2025; that calendar's
    January2026 dates are also US exchange sessions. No next-year price, FX, or
    distribution is needed to retain the full21-session frozen-mark horizon.
    """
    source = bundle.native
    price = np.array([snapshot.prices_usd[t] for t in ASSETS])
    start = int(source.closes.searchsorted(snapshot.at_kst, side="right"))
    closes = source.closes
    missing = start + 23 - len(closes)  # horizon plus T+2 settlement padding
    if missing > 0:
        last = closes[-1].tz_convert("America/New_York").normalize().tz_localize(None)
        extension = pd.date_range(last + _US_BUSINESS_DAY, periods=missing, freq=_US_BUSINESS_DAY)
        closes = pd.DatetimeIndex(closes.append(kst_closes(extension)))
    count = len(closes)
    end = int(np.searchsorted(source.fx_index, snapshot.at_kst.value, side="right"))
    indices = np.concatenate((source.fx_index[:end], [snapshot.at_kst.value + 1]))
    values = np.concatenate((source.fx_values[:end], [snapshot.fx_known_krw_per_usd]))
    return PortfolioMarket(
        closes, ASSETS, np.broadcast_to(price, (count, len(ASSETS))),
        np.zeros((0, len(ASSETS))), {}, indices, values,
        np.full(count, snapshot.fx_known_krw_per_usd),
    )


def weights(book: NativeBook, price: Array, fx: float) -> Array:
    nav = book.nav(price, fx)
    return np.concatenate((
        np.nan_to_num(book.shares * price) * fx / nav,
        [book.krw / nav, (book.usd + book.receivable.sum() + sum(s.usd for s in book.sales)) * fx / nav],
    ))


def action_at(choice: int, current: Array, g: Array) -> NativeDecision:
    alternatives = (current, g, 0.5 * (current + g), np.concatenate((np.zeros(len(ASSETS)), [1, 0])))
    q = alternatives[choice]
    if not np.isfinite(q).all() or q.min() < -1e-8 or abs(float(q.sum()) - 1) > 1e-8:
        raise AdaptiveNumericalError("P22_action", "invalid capital weights")
    # Normalize only floating-point dust at the action boundary, never debt.
    q = np.maximum(q, 0)
    q /= q.sum()
    # Common guard has one cash coordinate; preserve its currency proportions.
    cash = float(q[-2:].sum())
    guarded = feasibility_guard(np.concatenate((q[:-2], [cash])))
    krw = guarded.item(-1) if cash == 0 else guarded.item(-1) * (q.item(-2) / cash)
    return NativeDecision(
        {t: guarded.item(i) for i, t in enumerate(ASSETS) if guarded[i] > 0},
        krw_weight=krw, usd_weight=guarded.item(-1) - krw,
    )


def plan_tracking(
    bundle: AdaptiveMarketBundle, plan: NativePlan, snapshot: NativeSnapshot,
    covariance: Array, history: SaleBasisHistory, control: bool,
    *, compressed: bool = True,
) -> tuple[NativeDecision, tuple[int, ...], tuple[tuple[tuple[int, ...], float], ...]]:
    """Score every sequence; ``compressed=False`` is the daily reference oracle.

    Compression forks each first-stage book only at the second execution node.
    Between known funding/payment/settlement/decision events, frozen marks and
    account weights are constant, so daily loss is multiplied by the exact
    number of sessions. No sequence is pruned or chosen from realized returns.
    """
    market = frozen_market(bundle, snapshot)
    start = int(market.closes.searchsorted(snapshot.at_kst, side="right"))
    end = min(start + 21, len(market.closes))
    calendar = decision_dates(plan)
    next_decision = bisect_right(calendar, snapshot.at_kst)
    stages = {start: snapshot.at_kst}
    if not control and next_decision < len(calendar):
        next_at = calendar[next_decision]
        next_position = int(market.closes.searchsorted(next_at, side="right"))
        if next_position < end:
            stages[next_position] = next_at
    fundings = funding_dates(plan)
    first_funding = bisect_right(fundings, snapshot.at_kst)
    last_funding = bisect_right(fundings, market.closes[end - 1])
    deposits = {int(market.closes.searchsorted(at, side="right")): at
                for at in fundings[first_funding:last_funding]}
    g = np.zeros(len(ASSETS) + 2)
    g[[ASSETS.index(t) for t in GROWTH]] = (0.6, 0.2, 0.2)
    # Include old warmup holdings and USD cash risk in the tracking objective.
    names = list(GROWTH)
    risk = np.zeros((len(ASSETS) + 2, len(ASSETS) + 2))
    indices = [ASSETS.index(t) for t in names]
    risk[np.ix_(indices, indices)] = covariance
    # Cash FX and non-anchor holdings have observed trailing KRW covariance too.
    past = bundle.learning_krw[start - 252:start]
    active = [i for i in range(len(ASSETS)) if np.isfinite(past[:, i]).all()]
    fx_returns = ((1 + bundle.learning_krw[start - 252:start, 0])
                  / (1 + bundle.learning_usd[start - 252:start, 0]) - 1)
    panel = np.column_stack((past[:, active], fx_returns))
    decay = 0.97 ** np.arange(251, -1, -1)
    decay /= decay.sum()
    centered = panel - decay @ panel
    cov = (centered * decay[:, None]).T @ centered
    cov = 0.75 * cov + 0.25 * np.diag(np.diag(cov))
    cov[:len(active), :len(active)] += 1e-10 * np.eye(len(active))
    expanded = active + [len(ASSETS) + 1]
    risk[np.ix_(expanded, expanded)] = cov
    prices = np.asarray(market.price[start], dtype=np.float64)
    fx = snapshot.fx_known_krw_per_usd
    scores: list[tuple[tuple[int, ...], float]] = []
    first_actions: dict[tuple[int, ...], NativeDecision] = {}
    turnovers: dict[tuple[int, ...], float] = {}
    prefixes: dict[int, PlannerPrefix] = {}
    second_stage = list(stages)[1] if len(stages) == 2 else end
    for sequence in product(range(4), repeat=len(stages)):
        if compressed and sequence[0] in prefixes:
            prefix = prefixes[sequence[0]].fork()
            book, active_action, target = prefix.book, prefix.active, prefix.target
            protected, route_pending, tracking = prefix.protected, prefix.route_pending, prefix.tracking
            first_actions[sequence] = prefix.first_action
            slot, t = 1, second_stage
        else:
            book = shadow_book(snapshot, bundle, history, plan)
            active_action = NativeDecision({}, krw_weight=1)
            target = np.zeros(len(ASSETS))
            protected, route_pending, tracking = 0.0, False, 0.0
            slot, t = 0, start
        while t < end:
            if compressed and t == second_stage and sequence[0] not in prefixes:
                prefixes[sequence[0]] = PlannerPrefix(
                    book, active_action, target, protected, route_pending,
                    tracking, first_actions[sequence],
                ).fork()
            decision_at, funding_at = stages.get(t), deposits.get(t)
            paid = np.zeros(len(ASSETS))
            sell, allocation = np.zeros(len(ASSETS)), np.zeros(len(ASSETS))
            for at in sorted({d for d in (decision_at, funding_at) if d is not None}):
                pending = len(book.sales) + len(book.dividends)
                paid += book.advance(market, plan, at)
                route_pending |= len(book.sales) + len(book.dividends) < pending
                if at == funding_at:
                    book.krw += plan.monthly_krw
                    protected += plan.monthly_krw
                if at != decision_at:
                    continue
                active_action = action_at(sequence[slot], weights(book, prices, fx), g)
                if slot == 0:
                    first_actions[sequence] = active_action
                slot += 1
                target = np.array([active_action.security_weights.get(ticker, 0) for ticker in ASSETS])
                protected = 0
                route_pending = False
                paid.fill(0)
                buffer = _cash_targets(
                    book, active_action, prices, fx, snapshot.fx_quote_krw_per_usd,
                    at, plan, discretionary=True,
                )
                total = book.nav(prices, fx) / fx
                held = np.nan_to_num(book.shares * prices) + book.receivable
                sell = np.divide(
                    np.maximum(held - target * total, 0), prices,
                    out=np.zeros(len(ASSETS)), where=prices > 0,
                )
                sell = np.minimum(sell, book.shares)
                deficit = np.maximum(target * total - np.nan_to_num((book.shares - sell) * prices), 0)
                if deficit.sum() > 0:
                    allocation = max(0.0, book.spendable_usd - buffer) * deficit / deficit.sum()
            pending = len(book.sales) + len(book.dividends)
            paid += book.advance(market, plan, market.closes[t])
            route_pending |= len(book.sales) + len(book.dividends) < pending
            if decision_at is not None:
                book.sell(sell, market, plan, t)
                book.buy(allocation, market, plan, t)
            reinvest = np.where((book.shares > 0) & (target > 0), paid, 0)
            book.buy(reinvest, market, plan, t)
            if decision_at is None and route_pending:
                buffer = _cash_targets(
                    book, active_action, prices, fx, fx, market.closes[t], plan,
                    discretionary=False, protected_krw=protected,
                )
                total = (book.nav(prices, fx) - min(protected, book.krw)) / fx
                held = np.nan_to_num(book.shares * prices) + book.receivable
                deficit = np.maximum(target * total - held, 0)
                if deficit.sum() > 0:
                    book.buy(max(0.0, book.spendable_usd - buffer) * deficit / deficit.sum(), market, plan, t)
                route_pending = False
            delta = weights(book, prices, fx) - g
            next_t = t + 1
            # A payment arriving after a decision may leave a saved-intent
            # routing task for tomorrow even though its event is now removed.
            if compressed and not route_pending:
                events = [
                    end, *(k for k in stages if k > t), *(k for k in deposits if k > t),
                    *(int(market.closes.searchsorted(p.settle, side="left")) for p in book.purchases),
                    *(int(market.closes.searchsorted(s.settle, side="right")) for s in book.sales),
                    *(int(market.closes.searchsorted(d.pay, side="left")) for d in book.dividends),
                ]
                next_t = min(k for k in events if k > t)
            tracking += (next_t - t) * float(2 * delta @ risk @ delta)
            t = next_t
        # Pending sales still create a predicted tax liability beyond day21.
        for settle in sorted({s.settle for s in book.sales}):
            _ = book.advance(market, plan, settle + pd.Timedelta(nanoseconds=1))
        incremental_tax = sum(book.annual_tax.values()) - sum(snapshot.capital_gains_tax_by_year_krw.values())
        costs = sum(e.fee_krw + e.fee_usd * fx for e in book.audit)
        scores.append((sequence, tracking + (costs + incremental_tax) / snapshot.nav_krw))
        turnovers[sequence] = sum(e.amount_usd for e in book.audit if e.kind in ("buy", "sell"))
    chosen = min(scores, key=lambda pair: (pair[1], turnovers[pair[0]], pair[0]))[0]
    return first_actions[chosen], chosen, tuple(scores)
