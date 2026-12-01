"""Stateful native KRW/USD execution on an existing PortfolioMarket.

Example::

    from omq.engine.native_decisions import NativeDecision, NativePlan
    result = run_native_dca(
        market, NativePlan("2020-01-01", "2025-12-01"),
        policy_factory=lambda: lambda snapshot: NativeDecision(
            {"QQQ": 0.8}, krw_weight=0.2,
        ),
    )

Callbacks are monthly by default; NativePlan.decision_dates can replace the
decision calendar (e.g. weekly), independently of monthly funding. Only those
callbacks are discretionary. Saved targets route newly
settled cash mechanically; they do not cause daily sales or daily currency
timing decisions. Fractional securities, payment-date distributions, historic
T+n session settlement, pooled KRW basis and Korean annual gain netting follow
the legacy approximations. Basis is finalized only once settlement is known.
Cash already paid before a decision belongs to that decision's available
balance; it cannot also execute an old dividend-reinvestment instruction.

Native cash conservation intentionally replaces two legacy approximations:
TWR removes the actual contribution, not its execution-FX-rescaled proxy;
funding a KRW tax reserve from USD incurs a real FX spread. Thus legacy TWR
with changing funding FX, and taxed interim rotations with nonzero spreads,
are not exact parity cases. Final sale tax is paid after terminal conversion.
No exemption harvesting or research-policy logic is implemented here.
"""

from collections.abc import Callable, Mapping
from typing import assert_never

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.engine.native_accounting import Dividend, NativeBook
from omq.engine.native_actions import contribution_allocation
from omq.engine.native_corporate_actions import apply_share_changes
from omq.engine.native_constraints import (
    NativeBuyRestriction, NativeMandatoryExit, restrict_buys, validate_constraints,
)
from omq.engine.native_decisions import (
    DecisionAudit, ExecutionAudit, NativeDecision, NativeLedgerError,
    NativeBuyOnly, NativeHold, NativeObservation, NativeObserver,
    NativePlan, NativePolicy, NativeSnapshot, frozen_map,
)
from omq.engine.native_results import NativeResult, finish_result
from omq.engine.portfolio_dca import PortfolioMarket, _fx_asof, _settlement


def _target(
    decision: NativeDecision, market: PortfolioMarket, plan: NativePlan,
    at: pd.Timestamp,
) -> NDArray[np.float64]:
    weights = np.array([decision.security_weights.get(t, 0.0) for t in market.tickers])
    all_weights = np.concatenate(
        (weights, [decision.krw_weight, decision.usd_weight]), dtype=np.float64,
    )
    if (
        set(decision.security_weights) - set(market.tickers)
        or not np.isfinite(all_weights).all()
        or (all_weights < 0).any() or abs(float(all_weights.sum()) - 1) > 1e-9
    ):
        raise NativeLedgerError("invalid_target", "Unknown assets or invalid NAV weights", at)
    fraction = decision.convert_krw_fraction
    if fraction is not None and (
        not np.isfinite(fraction) or not 0 <= fraction <= 1
        or plan.rebalance != "buy_underweight"
        or decision.krw_weight != 0 or decision.usd_weight != 0
    ):
        raise NativeLedgerError(
            "invalid_conversion_fraction",
            "C2 requires buy_underweight, zero cash targets and a fraction in [0, 1]", at,
        )
    return weights


def _snapshot(
    book: NativeBook, market: PortfolioMarket, plan: NativePlan,
    funding: pd.Timestamp, buy: int, contributions: int, contribution: float,
) -> NativeSnapshot:
    prior = buy - 1
    quote = prior - plan.fx_quote_lag_sessions
    fx = _fx_asof(market, funding)
    prices = np.asarray(market.price, dtype=np.float64)[prior, :]
    fx_close = np.asarray(market.fx_close, dtype=np.float64)
    nav = book.nav(prices, fx)
    def ticker_map(values: NDArray[np.float64]) -> Mapping[str, float]:
        return frozen_map({
            ticker: values.item(asset) for asset, ticker in enumerate(market.tickers)
        })
    return NativeSnapshot(
        at_kst=funding, prior_close_at_kst=market.closes[prior],
        fx_quote_at_kst=market.closes[quote],
        fx_quote_krw_per_usd=fx_close.item(quote),
        fx_known_krw_per_usd=fx,
        contribution_krw=contribution,
        total_contributed_krw=contributions * plan.monthly_krw,
        prices_usd=ticker_map(prices), shares=ticker_map(book.shares),
        basis_finalized_krw=ticker_map(book.basis),
        basis_provisional_krw=ticker_map(book.provisional()),
        receivable_usd=ticker_map(book.receivable),
        security_weights=ticker_map(np.nan_to_num(book.shares * prices) * fx / nav),
        krw_weight=book.krw / nav, usd_weight=book.usd * fx / nav,
        spendable_krw=book.krw, spendable_usd=book.spendable_usd, tax_reserve_krw=book.reserve,
        nav_krw=nav, realized_gain_by_year_krw=frozen_map(book.annual_gains),
        capital_gains_tax_by_year_krw=frozen_map(book.annual_tax),
        gross_dividends_by_year_krw=frozen_map(book.annual_dividends),
        pending_events=book.events(market.tickers),
        blocked_usd=book.blocked_usd,
    )


def _cash_targets(
    book: NativeBook, decision: NativeDecision, price: NDArray[np.float64],
    fx: float, quote: float, at: pd.Timestamp, plan: NativePlan,
    *, discretionary: bool, protected_krw: float = 0.0,
) -> float:
    """Route only cash; return the desired USD cash buffer in dollars."""
    protected = min(protected_krw, book.krw)
    available = book.krw - protected
    nav = book.nav(price, fx) - protected
    if decision.convert_krw_fraction is not None:
        if discretionary:
            book.to_usd(available * decision.convert_krw_fraction, quote, at, plan)
        return 0.0
    krw_target = nav * decision.krw_weight
    if available > krw_target:
        book.to_usd(available - krw_target, quote, at, plan)
    elif available < krw_target:
        book.to_krw(
            min(book.spendable_usd, (krw_target - available) / (quote * (1 - plan.fx_spread))),
            quote, at, plan,
        )
    return (book.nav(price, fx) - protected) * decision.usd_weight / fx


def run_native_dca(
    market: PortfolioMarket, plan: NativePlan,
    *, policy_factory: Callable[[], NativePolicy],
    share_multipliers: NDArray[np.float64] | None = None,
    buy_restrictions: tuple[NativeBuyRestriction, ...] = (),
    mandatory_exits: tuple[NativeMandatoryExit, ...] = (),
) -> NativeResult:
    """Run one isolated account; instantiate the policy exactly once per run.

    Funding dates are original first KST weekdays at 09:00, not FX/trade dates.
    A decision concurrent with funding sees the deposit; other decisions have
    ``contribution_krw=0``. Trades execute next US close;
    sizing uses the snapshot's prior close. Market arrays are read by the
    executor only. Invalid decisions or unfundable taxes raise NativeLedgerError
    rather than borrowing or silently repairing targets. Opt-in buy restrictions
    map purchases only, using the decision snapshot for discretionary orders and
    then-known settled collateral for mechanical orders. Policies choose their
    own raw/mapped targets at a decision using ``settled_collateral_krw``.

    Optional ``policy.observe_close(NativeObservation)`` runs once per completed
    pre-liquidation close, after cash/settlement/fills, and returns no order.
    ``NativeHold`` and ``NativeBuyOnly`` retain standing settlement/DRIP intent.
    Mandatory exits do not call the policy. Their proceeds remain protected USD
    through the inclusive block end (except compulsory tax), then can follow
    standing intent. No availability field duplicates the known price NaNs.

    P22/P24 arithmetic seams: NativeBook.nav/buy/sell/advance implement cash,
    pooled/provisional basis, settlement and tax. NativeSnapshot.pending_events,
    basis_* and realized_gain_by_year_krw expose known state; _settlement gives
    due dates and _fx_asof gives causal FX. A shadow planner must supply frozen
    known-price/FX inputs and only already-earned payments, never the future
    real market arrays. No planner or shadow tax is booked by this runner.
    """
    validate_constraints(market.tickers, buy_restrictions, mandatory_exits)
    rates = (
        plan.transaction_cost, plan.fx_spread, plan.sell_band,
        plan.us_dividend_withholding, plan.capital_gains_rate,
    )
    if (
        any(not np.isfinite(rate) or not 0 <= rate < 1 for rate in rates)
        or not np.isfinite(plan.monthly_krw) or plan.monthly_krw <= 0
        or plan.fx_quote_lag_sessions < 0
        or not np.isfinite(plan.annual_gain_exemption_krw)
        or plan.annual_gain_exemption_krw < 0
        or not np.isfinite(plan.other_comprehensive_krw)
        or plan.other_comprehensive_krw < 0
        or not np.isfinite(plan.min_trade_usd) or plan.min_trade_usd < 0
        or set(plan.sellable or ()) - set(market.tickers)
    ):
        raise NativeLedgerError("invalid_plan", "Invalid costs, funding, tax or sellable set")
    if plan.rebalance not in ("buy_underweight", "pro_rata", "sell_rebalance"):
        raise NativeLedgerError("invalid_plan", "Unknown rebalance mode")
    closes = market.closes
    price = np.asarray(market.price, dtype=np.float64)
    distributions = np.asarray(market.dividend, dtype=np.float64)
    fx_close = np.asarray(market.fx_close, dtype=np.float64)
    if share_multipliers is not None and (
        share_multipliers.shape != price.shape
        or not np.isfinite(share_multipliers).all()
        or (share_multipliers <= 0).any()
    ):
        raise NativeLedgerError("invalid_corporate_actions", "Share multipliers must match prices and be positive")
    if (
        len(closes) < 2 or closes.tz is None or not closes.is_monotonic_increasing
        or closes.has_duplicates or len(set(market.tickers)) != len(market.tickers)
        or price.shape != (len(closes), len(market.tickers))
        or market.dividend.shape != price.shape
        or not np.isfinite(market.fx_close).all() or (market.fx_close <= 0).any()
        or not np.isfinite(market.fx_values).all() or (market.fx_values <= 0).any()
    ):
        raise NativeLedgerError("invalid_market", "Invalid shape, close index or FX")
    months = pd.date_range(plan.first_month, plan.last_month, freq="MS")
    if len(months) == 0:
        raise NativeLedgerError("invalid_window", "No funding months")
    fundings = [
        (day + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for day in months
    ]
    month_after = (months[-1] + pd.offsets.MonthBegin(1)).tz_localize("America/New_York")
    liq = int(closes.searchsorted(month_after.tz_convert("Asia/Seoul"), side="left")) - 1
    funding_sessions: dict[int, pd.Timestamp] = {}
    for funding in fundings:
        buy = int(closes.searchsorted(funding, side="right"))
        if buy > liq or buy < 1 or buy in funding_sessions:
            raise NativeLedgerError("invalid_window", "Funding outside distinct trading sessions", funding)
        funding_sessions[buy] = funding
    dates = tuple(fundings) if plan.decision_dates is None else plan.decision_dates
    orders: dict[int, pd.Timestamp] = {}
    previous: pd.Timestamp | None = None
    for date in dates:
        if date.tzinfo is None or pd.isna(date):
            raise NativeLedgerError("invalid_calendar", "Decision dates must be timezone-aware")
        at = date.tz_convert("Asia/Seoul")
        buy = int(closes.searchsorted(at, side="right"))
        if (
            at < fundings[0] or buy > liq or buy - 1 - plan.fx_quote_lag_sessions < 0
            or buy in orders or (previous is not None and at <= previous)
        ):
            raise NativeLedgerError(
                "invalid_calendar", "Decisions must increase within the window, one per close", at,
            )
        orders[buy] = at
        previous = at
    start = min(funding_sessions)
    count = len(market.tickers)
    book = NativeBook.empty(count)
    policy = policy_factory()
    observer = policy if isinstance(policy, NativeObserver) else None
    exit_sessions: dict[int, list[NativeMandatoryExit]] = {}
    for event in mandatory_exits:
        session = int(closes.searchsorted(event.decision_at_kst, side="right"))
        if session < len(closes) and closes[session] > event.buy_block_through_kst:
            raise NativeLedgerError("invalid_constraints", "Buy block ends before mandatory fill")
        exit_sessions.setdefault(session, []).append(event)
    decisions: list[DecisionAudit] = []
    values = np.zeros(liq - start + 1)
    flows = np.zeros_like(values)
    recorded = np.zeros((len(values), count))
    cash_rows: list[dict[str, float]] = []
    active = NativeDecision({}, krw_weight=1.0)
    weights = np.zeros(count)
    route_pending = False
    contributions = 0
    protected_krw = 0.0
    can_sell = np.array([
        plan.sellable is None or ticker in plan.sellable for ticker in market.tickers
    ])
    for t in range(start, liq + 1):
        at, now = closes[t], price[t, :]
        prior_price = price[t - 1, :]
        fx = fx_close.item(t)
        paid = np.zeros(count)
        funding = funding_sessions.get(t)
        decision_at = orders.get(t)
        allocation = np.zeros(count)
        sell = np.zeros(count)
        new_intent = False
        blocked = tuple(sorted({
            event.ticker for event in mandatory_exits
            if event.decision_at_kst <= at <= event.buy_block_through_kst
        }))
        for event_at in sorted({date for date in (funding, decision_at) if date is not None}):
            pending_count = len(book.sales) + len(book.dividends)
            blocked_before = book.blocked_usd
            paid += book.advance(market, plan, event_at)
            route_pending |= len(book.sales) + len(book.dividends) < pending_count
            route_pending |= book.blocked_usd < blocked_before
            contribution = 0.0
            if event_at == funding:
                contribution = plan.monthly_krw
                contributions += 1
                book.krw += contribution
                protected_krw += contribution
                flows[t - start] += contribution
                book.audit.append(ExecutionAudit(event_at, "funding", amount_krw=contribution))
            if event_at != decision_at:
                continue
            snapshot = _snapshot(book, market, plan, event_at, t, contributions, contribution)
            action = policy(snapshot)
            decisions.append(DecisionAudit(snapshot, action))
            match action:
                case NativeHold():
                    continue
                case NativeBuyOnly():
                    before_krw = book.krw
                    allocation = contribution_allocation(
                        action, snapshot, book, market, plan, float(paid.sum()),
                    )
                    protected_krw = max(0.0, protected_krw - (before_krw - book.krw))
                    if buy_restrictions:
                        allocation = restrict_buys(
                            allocation, snapshot, buy_restrictions, (), book.audit,
                        )
                    continue
                case NativeDecision():
                    active = action
                case unreachable:
                    assert_never(unreachable)
            new_intent = True
            route_pending = False
            protected_krw = 0.0
            weights = _target(active, market, plan, event_at)
            # Known paid cash is now governed by this decision, not both the
            # decision and an old DRIP. Payments after it still use saved intent.
            paid.fill(0.0)
            buffer = _cash_targets(
                book, active, prior_price, snapshot.fx_known_krw_per_usd,
                snapshot.fx_quote_krw_per_usd, event_at, plan, discretionary=True,
            )
            held = np.nan_to_num(book.shares * prior_price) + book.receivable
            total = book.nav(prior_price, snapshot.fx_known_krw_per_usd)
            # C2's retained KRW is not a security purchase target.
            if active.convert_krw_fraction is not None:
                total -= book.krw
            total /= snapshot.fx_known_krw_per_usd
            target = weights * total
            spend = max(0.0, book.spendable_usd - buffer)
            match plan.rebalance:
                case "sell_rebalance":
                    sell = np.divide(
                        np.maximum(held - target - plan.sell_band * total, 0.0),
                        prior_price, out=np.zeros(count), where=prior_price > 0,
                    )
                    sell = np.where(can_sell, np.minimum(sell, book.shares), 0.0)
                    deficit = np.maximum(
                        target - np.nan_to_num((book.shares - sell) * prior_price), 0.0,
                    )
                case "pro_rata":
                    deficit = weights
                case "buy_underweight":
                    deficit = weights if t == start else np.maximum(target - held, 0.0)
                case unreachable:
                    assert_never(unreachable)
            if deficit.sum() > 0:
                allocation = spend * deficit / deficit.sum()
            if buy_restrictions:
                allocation = restrict_buys(
                    allocation, snapshot, buy_restrictions, (), book.audit,
                )

        # Only now is this execution close observable; funding policy has run.
        for asset in map(int, np.flatnonzero(distributions[t, :])):
            if book.shares[asset] <= 0:
                continue
            gross = book.shares.item(asset) * prior_price.item(asset) * distributions.item(t, asset)
            pay = market.payment[(t, asset)]
            if pay < at or not np.isfinite(gross) or gross < 0:
                raise NativeLedgerError("invalid_dividend", "Invalid payment or distribution", at)
            dividend = Dividend(asset, at, pay, gross, gross * (1 - plan.us_dividend_withholding))
            book.dividends.append(dividend)
            book.receivable[asset] += dividend.net_usd
        pending_count = len(book.sales) + len(book.dividends)
        blocked_before = book.blocked_usd
        paid += book.advance(market, plan, at)
        route_pending |= len(book.sales) + len(book.dividends) < pending_count
        route_pending |= book.blocked_usd < blocked_before

        if share_multipliers is not None:
            factors = share_multipliers[t]
            apply_share_changes(book, factors, market, plan, t)
            sell *= factors
        for event in exit_sessions.get(t, ()):
            asset = market.tickers.index(event.ticker)
            quantities = np.zeros(count)
            quantities[asset] = book.shares[asset]
            book.audit.append(ExecutionAudit(event.decision_at_kst, "mandatory_exit", event.ticker))
            book.sell(
                quantities, market, plan, t, mandatory=True,
                cash_block_through=event.buy_block_through_kst,
            )
            sell[asset] = 0.0
        if blocked:
            # A later announcement can cancel an already sized buy, but cannot
            # resize other targets or manufacture a new signal.
            known = _snapshot(book, market, plan, at, t + 1, contributions, 0.0)
            allocation = restrict_buys(allocation, known, (), blocked, book.audit)
        def mechanical_buy(amounts: NDArray[np.float64], committed: float = 0.0) -> None:
            if (buy_restrictions or blocked) and np.any(amounts > 0):
                known = _snapshot(book, market, plan, at, t + 1, contributions, 0.0)
                amounts = restrict_buys(
                    amounts, known, buy_restrictions, blocked, book.audit,
                    committed_usd=committed,
                )
            book.buy(amounts, market, plan, t)
        # Buy-only legacy distributions reinvest before the funding purchase.
        if plan.rebalance != "sell_rebalance" and t < liq:
            mechanical_buy(paid, float(allocation.sum()))
        if decision_at is not None:
            book.sell(sell, market, plan, t)
            book.buy(allocation, market, plan, t)
        if plan.rebalance == "sell_rebalance" and t < liq:
            reinvest = np.where((book.shares > 0) & (weights > 0), paid, 0.0)
            mechanical_buy(reinvest)
            # Cash available before funding was sized into its order. Only
            # non-funding closes perform saved-intent residual routing.
            if not new_intent and route_pending:
                buffer = _cash_targets(
                    book, active, now, fx, fx,
                    at, plan, discretionary=False, protected_krw=protected_krw,
                )
                held = np.nan_to_num(book.shares * now) + book.receivable
                total = (
                    book.nav(now, fx) - min(protected_krw, book.krw)
                ) / fx
                deficit = np.maximum(weights * total - held, 0.0)
                spend = max(0.0, book.spendable_usd - buffer)
                if deficit.sum() > 0 and spend > 0:
                    mechanical_buy(spend * deficit / deficit.sum())
                route_pending = False
        if np.any((book.shares > 0) & (~np.isfinite(now) | (now <= 0))):
            raise NativeLedgerError("missing_mark", "Held security has no valid price", at)
        nav = book.nav(now, fx)
        if nav <= 0 or book.krw < -1e-6 or book.usd < -1e-9:
            raise NativeLedgerError("cash_shortfall", "Nonpositive NAV or negative cash", at)
        values[t - start] = nav
        recorded[t - start] = np.nan_to_num(book.shares * now) * fx / nav
        pending = sum(s.usd for s in book.sales)
        cash_rows.append({
            "spendable_krw": book.krw, "spendable_usd": book.spendable_usd,
            "tax_reserve_krw": book.reserve, "tax_liability_krw": book.reserve,
            "receivable_usd": float(book.receivable.sum()), "pending_sales_usd": pending,
            "pending_purchase_basis_usd": sum(p.remaining_usd for p in book.purchases),
            "krw_weight": book.krw / nav, "usd_weight": book.usd * fx / nav,
            "receivable_weight": float(book.receivable.sum()) * fx / nav,
            "pending_sales_weight": pending * fx / nav,
            "gross_assets_krw": nav + book.reserve, "nav_krw": nav,
            "contribution_krw": flows[t - start],
        })
        if mandatory_exits:
            cash_rows[-1]["blocked_usd"] = book.blocked_usd
        if observer is not None:
            observer.observe_close(NativeObservation(at, nav, flows.item(t - start)))

    # Pre-liquidation risk path stops above; terminal costs/tax enter XIRR.
    terminal_values = np.nan_to_num(book.shares * price[liq, :])
    final_weights = {
        ticker: terminal_values.item(asset) / float(terminal_values.sum())
        if terminal_values.sum() > 0 else 0.0
        for asset, ticker in enumerate(market.tickers)
    }
    book.sell(book.shares.copy(), market, plan, liq, terminal=True)
    settle = _settlement(market, liq)
    # Distributions earned before liquidation but paid afterwards are separate
    # receipts even when paid before the final security settlement.
    later: list[tuple[pd.Timestamp, float]] = []
    for dividend in book.dividends:
        fx = _fx_asof(market, dividend.pay)
        year = dividend.pay.tz_convert("America/New_York").year
        book.annual_dividends[year] = book.annual_dividends.get(year, 0.0) + dividend.gross_usd * fx
        later.append((dividend.pay, dividend.net_usd * fx * (1 - plan.fx_spread)))
        book.audit.append(ExecutionAudit(
            dividend.pay, "dividend", market.tickers[dividend.asset],
            amount_usd=dividend.net_usd, amount_krw=dividend.gross_usd * fx,
        ))
        book.audit.append(ExecutionAudit(
            dividend.pay, "usd_to_krw", amount_usd=dividend.net_usd,
            amount_krw=later[-1][1], fee_krw=dividend.net_usd * fx * plan.fx_spread,
        ))
    book.dividends.clear()
    _ = book.advance(market, plan, settle, terminal=True)
    book.to_krw(book.usd, _fx_asof(market, settle), settle, plan)
    sale_net = book.krw + book.reserve - sum(book.annual_tax.values())
    return finish_result(
        market, plan, book, fundings, start, liq, settle, values, flows,
        recorded, cash_rows, final_weights, sale_net, later, decisions,
    )
