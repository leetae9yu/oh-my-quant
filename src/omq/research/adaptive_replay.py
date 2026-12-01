"""Fresh-account replay jobs; no splicing balances, taxes or path-dependent state."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from omq.engine.native_constraints import NativeBuyRestriction, NativeMandatoryExit
from omq.engine.native_decisions import NativeDecision, NativePlan, NativePolicy
from omq.engine.native_ledger import run_native_dca
from omq.engine.native_results import NativeResult
from omq.research.adaptive_accounts import DrawdownPolicy, SignalPolicy
from omq.research.adaptive_contextual import CONTEXTS, prepare_context
from omq.research.adaptive_evaluation import evaluation_windows
from omq.research.adaptive_execution import make_execution_policy
from omq.research.adaptive_registry import Cadence, PolicySpec, decision_dates, registered_policies
from omq.research.adaptive_signal_io import file_digest, load_signals, preparation_fingerprint
from omq.research.adaptive_types import AdaptiveMarketBundle, PreparedSignals

type Accounting = Literal["taxed", "gross", "cost_only", "whole_10usd", "trade_30bp"]


@dataclass(frozen=True, slots=True)
class AccountCase:
    first: str
    last: str
    accounting: Accounting = "taxed"
    full_sample: bool = False

    @property
    def key(self) -> str:
        return f"{self.first}__{self.last}__{self.accounting}"


def account_cases() -> tuple[AccountCase, ...]:
    # Later-cohort windows are a subset of identical fresh2000-cohort windows.
    # Cache only identical start/end/accounts, never a slice of another account.
    full_accounting: tuple[Accounting, ...] = ("taxed", "gross", "cost_only")
    cases = [
        AccountCase(first, "2025-12", accounting, True)
        for first in ("2000-01", "2007-06", "2010-01")
        for accounting in full_accounting
    ]
    cases.extend(AccountCase(first, last) for first, last, _ in evaluation_windows("2000-01"))
    cases.extend((
        AccountCase("2007-06", "2025-12", "whole_10usd", True),
        AccountCase("2007-06", "2025-12", "trade_30bp", True),
    ))
    return tuple(cases)


def replay_fingerprint(root: Path) -> str:
    digest = hashlib.sha256(preparation_fingerprint(root).encode())
    files = sorted({
        *root.glob("src/omq/engine/*.py"),
        *root.glob("src/omq/research/adaptive_execution*.py"),
        *(root / f"src/omq/research/adaptive_{part}.py" for part in ("accounts", "contextual", "evaluation", "replay")),
        root / "scripts/run_adaptive_accounts.py", root / "uv.lock", root / "pyproject.toml",
    })
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(bytes.fromhex(file_digest(path)))
    return digest.hexdigest()


def policy_spec(name: str) -> PolicySpec | None:
    if name in ("SPY", "QQQ"):
        return None
    mechanism, cadence = name.rsplit("_", 1)
    if mechanism in CONTEXTS:
        return PolicySpec(mechanism, Cadence(cadence))
    for spec in registered_policies():
        if name == spec.name:
            return spec
        control = replace(spec, control=True)
        if name == control.name:
            return control
    raise ValueError(f"Unregistered account policy: {name}")


def account_plan(bundle: AdaptiveMarketBundle, name: str, case: AccountCase) -> NativePlan:
    spec = policy_spec(name)
    cadence = Cadence.MONTHLY if spec is None else spec.cadence
    dates = decision_dates(bundle.native, cadence, case.first + "-01", case.last + "-01")
    plan = NativePlan(
        case.first + "-01", case.last + "-01",
        rebalance="buy_underweight" if spec is None or spec.mechanism == "P23" else "sell_rebalance",
        decision_dates=dates, sell_band=0,
    )
    if case.accounting in ("gross", "cost_only"):
        plan = replace(plan, us_dividend_withholding=0, capital_gains_rate=0, korean_dividend_tax=False)
    if case.accounting == "gross":
        plan = replace(plan, transaction_cost=0, fx_spread=0)
    elif case.accounting == "whole_10usd":
        plan = replace(plan, fractional_shares=False, min_trade_usd=10)
    elif case.accounting == "trade_30bp":
        plan = replace(plan, transaction_cost=.003)
    return plan


def run_account(
    bundle: AdaptiveMarketBundle, root: Path, name: str, case: AccountCase,
    signals: dict[str, tuple[PreparedSignals, PreparedSignals]],
) -> tuple[NativeResult, NativePolicy]:
    spec, plan = policy_spec(name), account_plan(bundle, name, case)
    policy: NativePolicy
    if spec is None:
        policy = lambda snapshot: NativeDecision({name: 1.0})
    else:
        match spec.mechanism:
            case "P17" | "P18":
                policy = DrawdownPolicy(bundle, spec.mechanism, control=spec.control)
            case "P21" | "P22" | "P23" | "P24":
                policy = make_execution_policy(spec.mechanism, bundle, plan, control=spec.control)
            case "C_G" | "C_A" | "C_S" | "C_B" | "C_L":
                if spec.mechanism not in signals:
                    context = prepare_context(bundle, spec.mechanism)
                    signals[spec.mechanism] = (context, context)
                policy = SignalPolicy(bundle, signals[spec.mechanism][0])
            case model:
                if model not in signals:
                    signals[model] = load_signals(
                        root / "data/processed/adaptive_models/signals", model, preparation_fingerprint(root),
                    )
                policy = SignalPolicy(bundle, signals[model][int(spec.control)])
    # Exactly one fresh policy above is consumed by this one account invocation.
    result = run_native_dca(
        bundle.native, plan, policy_factory=lambda: policy,
        share_multipliers=bundle.share_multipliers,
        buy_restrictions=(NativeBuyRestriction("QLD", "QQQ"),),
        mandatory_exits=tuple(NativeMandatoryExit(
            event.ticker, event.known_at_kst, event.blocked_until_kst,
        ) for event in bundle.blackouts),
    )
    for event in bundle.blackouts:
        if result.daily_weights is not None and event.ex_at_kst in result.daily_weights.index:
            if result.daily_weights.loc[event.ex_at_kst, event.ticker] != 0:
                raise RuntimeError("Noncash ex-date holding survived the mandatory corporate exit")
    return result, policy


def monthly_log_returns(result: NativeResult) -> pd.Series:
    dates = pd.DatetimeIndex(result.daily_twr_krw.index)
    months = dates.tz_convert("America/New_York").tz_localize(None).to_period("M")
    return pd.Series(np.log1p(result.daily_twr_krw.to_numpy(dtype=float)), index=months).groupby(level=0).sum()
