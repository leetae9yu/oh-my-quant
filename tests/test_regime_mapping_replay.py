from dataclasses import replace

import pandas as pd

from scripts.run_regime_mapping import Accounting, Job, Window, evaluation_windows, judge, plan_for


def test_rolling_windows_have_exact_month_counts_and_labels() -> None:
    # Given
    windows = evaluation_windows("2007-06-01")
    # When
    rolling = [w for w in windows if w.horizon != "full"]
    # Then
    assert sum(w.horizon == "10y" for w in rolling) == 104
    assert sum(w.horizon == "15y" for w in rolling) == 44
    for window in rolling:
        months = len(pd.period_range(window.first, window.last, freq="M"))
        assert months == {"10y": 120, "15y": 180}[window.horizon]


def test_accounting_preserves_target_policy_and_current_fx() -> None:
    # Given
    job = Job("actual_2007", "H0_hard", Window("full", "2007-06-01", "2025-12-01"))
    schedule = {"2007-06": {"QQQ": 0.75, "BIL": 0.25}}
    # When
    taxed = plan_for(job, schedule)
    costed = plan_for(replace(job, accounting=Accounting.COSTED), schedule)
    # Then
    assert taxed.monthly_weights == costed.monthly_weights == schedule
    assert taxed.fx_spread == costed.fx_spread == 0.005
    assert taxed.sell_band == costed.sell_band == 0.10
    assert taxed.capital_gains_rate == 0.22
    assert costed.capital_gains_rate == 0
    assert not taxed.harvest_exemption


def test_gates_use_matching_benchmarks_and_strict_signed_risk() -> None:
    # Given
    rows: list[dict[str, str | float]] = []
    for cohort, qqq_return in (("a", 0.10), ("b", 0.20)):
        for name, xirr, vol, mdd, cvar in (
            ("SPY", 0.05, 0.20, -0.30, -0.03),
            ("QQQ", qqq_return, 0.30, -0.50, -0.05),
            ("candidate", 0.15, 0.19, -0.29, -0.029),
            ("equal_risk", 0.25, 0.20, -0.30, -0.03),
        ):
            rows.append({"cohort": cohort, "horizon": "full", "first": "2000-01-01",
                         "last": "2025-12-01", "accounting": "taxed", "candidate": name,
                         "xirr": xirr, "vol": vol, "mdd": mdd, "cvar95": cvar})
    # When
    result = judge(pd.DataFrame(rows))
    # Then
    candidates = result[result["candidate"] == "candidate"]
    assert candidates["strict"].tolist() == [True, False]
    assert not result.loc[result["candidate"] == "equal_risk", "strict"].any()
