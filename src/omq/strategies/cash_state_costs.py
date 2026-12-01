"""Prior-price cost/settlement approximations, not future execution or tax quotes."""

import numpy as np
from numpy.typing import NDArray

from omq.engine.native_decisions import NativePlan, NativeSnapshot
from omq.research.risk_program_inputs import ASSETS

Array = NDArray[np.float64]


def current_exposure(snapshot: NativeSnapshot) -> Array:
    securities = np.asarray([snapshot.security_weights.get(asset, 0.0) for asset in ASSETS])
    # Receivables and pending sales are USD exposures, not spendable USD.
    usd = 1 - float(securities.sum()) - snapshot.krw_weight
    if usd < -1e-8:
        raise ValueError("Snapshot securities and KRW exceed its net NAV")
    return np.r_[securities, snapshot.krw_weight, max(0.0, usd)]


def projected_interim(snapshot: NativeSnapshot, target: Array, plan: NativePlan) -> tuple[Array, Array, Array, float]:
    """Pre-settlement holdings after modeled sells and spendable-cash purchases.

    Uses prior prices, fixed fees, and the snapshot's known FX. Pending proceeds
    cannot fund buys. Actual close moves, future dividends and settlement FX are
    intentionally absent. Returns normalized exposure, sells, buys, and FX cost.
    """
    current = current_exposure(snapshot)
    sell = np.maximum(current[:4] - target[:4] - plan.sell_band, 0)
    kept = current[:4] - sell
    nav, fx = snapshot.nav_krw, snapshot.fx_known_krw_per_usd
    krw = current[4]
    spendable = snapshot.spendable_usd * fx / nav
    currency_cost = 0.0
    usd = current[5] + float(sell.sum()) * (1 - plan.transaction_cost)
    if krw > target[4]:
        amount = krw - target[4]
        received = amount / (1 + plan.fx_spread)
        krw -= amount
        spendable += received
        usd += received
        currency_cost = amount - received
    elif krw < target[4]:
        amount = min(spendable, (target[4] - krw) / (1 - plan.fx_spread))
        krw += amount * (1 - plan.fx_spread)
        spendable -= amount
        usd -= amount
        currency_cost = amount * plan.fx_spread
    deficit = np.maximum(target[:4] - kept, 0)
    spend = max(0.0, spendable - target[5])
    buys = np.zeros(4) if deficit.sum() == 0 else spend * deficit / deficit.sum()
    interim = np.r_[kept + buys / (1 + plan.transaction_cost), krw, usd - float(buys.sum())]
    return interim / interim.sum(), sell, buys, currency_cost


def incremental_tax(snapshot: NativeSnapshot, sells: Array, plan: NativePlan) -> float:
    """Estimated incremental annual pooled-basis tax using only known basis."""
    gains = 0.0
    for i, asset in enumerate(ASSETS):
        position = snapshot.security_weights.get(asset, 0) * snapshot.nav_krw
        fraction = min(1.0, sells[i] * snapshot.nav_krw / position) if position > 0 else 0.0
        known_basis = snapshot.basis_finalized_krw.get(asset, 0) + snapshot.basis_provisional_krw.get(asset, 0)
        gains += sells[i] * snapshot.nav_krw * (1 - plan.transaction_cost) - fraction * known_basis
    # D decisions are first KST weekdays of the month. January's next US trade
    # and settlement are in the new year even if its funding is still NY Dec 31.
    year = snapshot.at_kst.year
    annual = snapshot.realized_gain_by_year_krw.get(year, 0.0)
    for event in snapshot.pending_events:
        if event.kind == "sale" and event.due_at_kst.tz_convert("America/New_York").year == year:
            annual += event.amount_usd * snapshot.fx_known_krw_per_usd - event.basis_finalized_krw - event.basis_provisional_krw
    before = max(0.0, annual - plan.annual_gain_exemption_krw)
    after = max(0.0, annual + gains - plan.annual_gain_exemption_krw)
    return plan.capital_gains_rate * (after - before) / snapshot.nav_krw
