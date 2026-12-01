"""Replay every registered fresh-account window for one policy and cache results."""

import argparse
import gzip
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import pandas as pd

from omq.engine.native_decisions import NativeLedgerError
from omq.research.adaptive_accounts import DrawdownPolicy, SignalPolicy
from omq.research.adaptive_contextual import CONTEXTS
from omq.research.adaptive_execution import ExecutionPolicy
from omq.research.adaptive_market import load_adaptive_market
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_registry import Cadence, registered_policies
from omq.research.adaptive_replay import account_cases, monthly_log_returns, replay_fingerprint, run_account
from omq.research.adaptive_types import PreparedSignals

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/adaptive_models/accounts"


def audit_json(value: object) -> object:
    """Serialize immutable policy audits without deepcopying mapping proxies."""
    if isinstance(value, pd.Timestamp):
        return str(value)
    if isinstance(value, np.ndarray):
        return cast(object, value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, object], value))
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    raise TypeError(f"Unsupported audit value: {type(value)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    names = ["SPY", "QQQ"]
    names.extend(f"{context}_{cadence.value}" for context in CONTEXTS for cadence in Cadence)
    for spec in registered_policies():
        names.extend((spec.name, replace(spec, control=True).name))
    _ = parser.add_argument("policy", choices=names)
    _ = parser.add_argument("--scope", choices=("full", "rolling", "all"), default="all")
    args = parser.parse_args()
    name, scope = cast(str, args.policy), cast(str, args.scope)
    contextual = name.rsplit("_", 1)[0] in CONTEXTS
    if contextual and scope == "rolling":
        parser.error("Context references have full-sample diagnostics only")
    fingerprint = replay_fingerprint(ROOT)
    bundle = load_adaptive_market()
    directory = OUTPUT / fingerprint / name
    directory.mkdir(parents=True, exist_ok=True)
    signals: dict[str, tuple[PreparedSignals, PreparedSignals]] = {}
    for case in account_cases():
        if contextual and not case.full_sample:
            continue
        if scope == "full" and not case.full_sample or scope == "rolling" and case.full_sample:
            continue
        marker = directory / f"{case.key}.json"
        if marker.exists():
            continue
        start = perf_counter()
        row: dict[str, object] = {
            "policy": name, "first": case.first, "last": case.last,
            "accounting": case.accounting, "full_sample": case.full_sample,
            "fingerprint": fingerprint,
        }
        try:
            result, policy = run_account(bundle, ROOT, name, case, signals)
            row.update({
                "status": "complete", "contributions": result.contributions,
                "paid_krw": result.paid_krw, "terminal_krw": result.terminal_krw,
                "xirr": result.xirr, "vol": result.vol, "mdd": result.mdd,
                "cvar95": result.cvar95, "twr_cagr": result.twr_cagr,
                "capital_gains_tax_krw": result.capital_gains_tax_krw,
                "korean_dividend_tax_krw": result.korean_dividend_tax_krw,
                "gross_dividends_krw": result.gross_dividends_krw,
                "us_withheld_krw": result.us_withheld_krw,
                "decision_count": len(result.decisions),
                "buy_count": sum(event.kind == "buy" for event in result.executions),
                "sell_count": sum(event.kind == "sell" for event in result.executions),
                "transaction_fees_usd": sum(event.fee_usd for event in result.executions if event.kind in ("buy", "sell")),
                "fx_fees_krw": sum(event.fee_krw for event in result.executions if event.kind in ("krw_to_usd", "usd_to_krw")),
            })
            if case.full_sample:
                prefix = directory / case.key
                monthly_log_returns(result).to_csv(prefix.with_suffix(".monthly.csv"))
                result.daily_twr_krw.to_csv(prefix.with_suffix(".returns.csv"))
                result.daily_cash.to_parquet(prefix.with_suffix(".cash.parquet"))
                if result.daily_weights is not None:
                    result.daily_weights.to_parquet(prefix.with_suffix(".weights.parquet"))
                # These are locally retained account traces, never raw-market publication.
                if isinstance(policy, (SignalPolicy, DrawdownPolicy, ExecutionPolicy)):
                    row["ready_decisions"] = sum(event.ready for event in policy.audit)
                    row["audited_decisions"] = len(policy.audit)
                    with gzip.open(prefix.with_suffix(".policy.jsonl.gz"), "wt") as stream:
                        for event in policy.audit:
                            _ = stream.write(json.dumps(event, default=audit_json) + "\n")
                np.savez_compressed(
                    prefix.with_suffix(".nav.npz"),
                    at_ns=result.daily_nav_krw.index.to_numpy(dtype="datetime64[ns]").astype(np.int64),
                    nav_krw=result.daily_nav_krw.to_numpy(dtype=float),
                )
                pd.DataFrame([
                    {"at_kst": str(event.at_kst), "kind": event.kind, "ticker": event.ticker,
                     "amount_krw": event.amount_krw, "amount_usd": event.amount_usd,
                     "shares": event.shares, "fee_krw": event.fee_krw, "fee_usd": event.fee_usd,
                     "basis_krw": event.basis_krw, "mandatory": event.mandatory}
                    for event in result.executions
                ]).to_parquet(prefix.with_suffix(".executions.parquet"))
        except (AdaptiveNumericalError, NativeLedgerError) as error:
            row.update(status="failed", detail=str(error))
        row["elapsed_s"] = perf_counter() - start
        _ = marker.write_text(json.dumps(row, indent=2) + "\n")
        print(f"ADAPTIVE ACCOUNT {name} {case.key} status={row['status']} elapsed_s={row['elapsed_s']}", flush=True)
    print(f"ADAPTIVE POLICY COMPLETE {name} scope={scope} fingerprint={fingerprint}", flush=True)


if __name__ == "__main__":
    main()
