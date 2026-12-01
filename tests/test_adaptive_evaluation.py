from dataclasses import replace

import numpy as np
import pandas as pd

from omq.research.adaptive_evaluation import InvestorMetrics, evaluation_windows, family_evidence, strict_goal
from omq.research.adaptive_registry import primary_identifiers
from omq.research.risk_program_inference import ComparisonPanel


def test_investor_goal_is_strict_and_uses_signed_native_losses() -> None:
    spy = InvestorMetrics(.10, .20, -.4, -.03)
    qqq = InvestorMetrics(.15, .30, -.6, -.05)
    candidate = InvestorMetrics(.16, .19, -.39, -.029)
    assert strict_goal(candidate, spy, qqq)
    for field, boundary in (("xirr", .15), ("vol", .20), ("mdd", -.4), ("cvar95", -.03)):
        assert not strict_goal(replace(candidate, **{field: boundary}), spy, qqq)


def test_all_monthly_rolling_windows_include_both_edges() -> None:
    assert len(evaluation_windows("2000-01")) == 193 + 133
    assert len(evaluation_windows("2007-06")) == 104 + 44
    assert ("2000-01", "2009-12", 10) in evaluation_windows("2000-01")
    assert ("2011-01", "2025-12", 15) in evaluation_windows("2000-01")


def test_incomplete_and_missing_calendar_slots_stay_in_the_full_family() -> None:
    months = tuple(pd.period_range("2000-01", "2025-12", freq="M").astype(str))
    differences = np.full((312, 72), np.nan)
    differences[:, 0] = .01
    differences[:, 1] = -.01
    differences[:200, 2] = 1
    complete = (True, True, True, *([False] * 69))
    result = family_evidence(ComparisonPanel(months, primary_identifiers(), differences, complete))
    assert len(result) == 72
    assert result.loc[0, "p_value"] == 1 / 20001
    assert result.loc[1, "p_value"] == 1
    assert result.loc[0, "p_holm"] == 72 / 20001
    assert np.isnan(result.loc[2, "p_value"])
    assert result.loc[2, "adjustment_input"] == 1
