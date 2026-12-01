import json
from pathlib import Path

import pytest

from scripts import run_conditional_policy


def test_failed_forecast_stages_cannot_reuse_stale_investment_schedules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: both statistical gates failed, but an old merged schedule exists.
    expected = {
        "B0_unconditional": {"2000-01": {"BIL": 1.0}},
        "B1_conditional": {"2000-01": {"QQQ": 0.5, "BIL": 0.5}},
    }
    _ = (tmp_path / "stage_decisions.json").write_text('{"A": false, "C": false}')
    _ = (tmp_path / "b_schedules.json").write_text(json.dumps(expected))
    _ = (tmp_path / "execution_schedules.json").write_text('{"A1_interactions": {}}')
    monkeypatch.setattr(run_conditional_policy, "LOCAL", tmp_path)
    # When: there are deliberately no A/C forecast files to load.
    schedules = run_conditional_policy.materialize_schedules()
    # Then: only the unconditional/conditional optimizer pair is eligible.
    assert schedules == expected
    assert json.loads((tmp_path / "execution_schedules.json").read_text()) == expected
