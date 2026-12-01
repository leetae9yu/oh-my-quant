import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_adaptive_accounts import audit_json
from omq.engine.native_decisions import NativeDecision
from omq.research.adaptive_replay import AccountCase, account_cases, account_plan, monthly_log_returns, run_account
from omq.research.adaptive_execution_common import ExecutionAudit
from tests.test_adaptive_allocation import synthetic_bundle


def test_replay_cases_cover_all_cohorts_and_sensitivities_without_path_splicing() -> None:
    cases = account_cases()
    assert len(cases) == len({case.key for case in cases}) == 337
    assert sum(case.full_sample for case in cases) == 11
    assert sum(not case.full_sample for case in cases) == 326
    assert all(case.first == "2007-06" for case in cases if case.accounting in ("whole_10usd", "trade_30bp"))


def test_account_variant_preserves_monthly_funding_and_p23_execution_contract() -> None:
    bundle = synthetic_bundle()
    baseline = account_plan(bundle, "QQQ", AccountCase("2000-01", "2000-03"))
    fx = account_plan(bundle, "P23_D", AccountCase("2000-01", "2000-03", "gross"))
    assert baseline.rebalance == fx.rebalance == "buy_underweight"
    assert baseline.monthly_krw == fx.monthly_krw == 500_000
    assert fx.transaction_cost == fx.fx_spread == fx.capital_gains_rate == fx.us_dividend_withholding == 0
    assert len(fx.decision_dates or ()) > len(baseline.decision_dates or ())


def test_public_replay_creates_fresh_path_state_and_correct_monthly_log_returns() -> None:
    bundle = synthetic_bundle()
    case = AccountCase("2000-01", "2000-03", "gross")
    first, policy1 = run_account(bundle, Path("."), "P18_W", case, {})
    second, policy2 = run_account(bundle, Path("."), "P18_W", case, {})
    assert policy1 is not policy2
    np.testing.assert_array_equal(first.daily_nav_krw.to_numpy(), second.daily_nav_krw.to_numpy())
    monthly = monthly_log_returns(first)
    assert len(monthly) == 3
    assert monthly.sum() == pytest.approx(np.log1p(first.daily_twr_krw.to_numpy()).sum())


def test_policy_audit_serializes_immutable_security_maps() -> None:
    at = pd.Timestamp("2000-01-03 09:00", tz="Asia/Seoul")
    audit = ExecutionAudit(at, at - pd.Timedelta(days=2), True, NativeDecision({"QQQ": 1}), "anchor")
    restored = json.loads(json.dumps(audit, default=audit_json))
    assert restored["action"]["security_weights"] == {"QQQ": 1}
    assert restored["ready"] is True
