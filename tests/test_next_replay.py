import json
from pathlib import Path

import pandas as pd
import pytest

from omq.research.next_replay import FAMILIES, ScheduleInputError, load_schedules
from scripts.run_next_experiments import jobs_for


def test_all_nine_policies_get_every_accounting_and_rolling_window() -> None:
    # Given
    names = ("SPY", "QQQ", *(name for family in FAMILIES.values() for name in family))
    # When
    jobs = jobs_for(names, False)
    # Then: 474 rolling windows + 2 whole cohorts x 3 accounting modes, each x 11.
    assert len(jobs) == 5280
    assert len(set(jobs)) == len(jobs)
    assert all(sum(j.candidate == name for j in jobs) == 480 for name in names)


def test_prelisting_qld_is_rejected_at_schedule_boundary(tmp_path: Path) -> None:
    # Given
    months = pd.period_range("2000-01", "2025-12", freq="M").astype(str)
    for family, names in FAMILIES.items():
        schedules = {name: {month: {"BIL": 1.0} for month in months} for name in names}
        if family == "h1":
            schedules["M01"]["2000-01"] = {"QLD": 0.1, "BIL": 0.9}
        _ = (tmp_path / f"{family}_schedules.json").write_text(json.dumps(schedules))
    # When / Then
    with pytest.raises(ScheduleInputError):
        _ = load_schedules(tmp_path)
