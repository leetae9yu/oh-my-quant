import numpy as np
import pandas as pd
import pytest

from omq.research.risk_program_inference import (
    PRIMARY_IDS, ComparisonPanel, InferenceInputError,
    adjust_registered_family, synchronous_evidence,
)


def test_synchronous_blocks_preserve_identical_comparison_evidence() -> None:
    # Given: identical time series occupy different comparison columns.
    months = tuple(str(m) for m in pd.period_range("2000-01", periods=48, freq="M"))
    values = 0.01 + 0.02 * np.sin(np.arange(48) / 5)
    panel = ComparisonPanel(months, ("a", "b"), np.column_stack([values, values]), (True, True))
    # When
    evidence = synchronous_evidence(panel)
    # Then: a new random draw per comparison would generally break this equality.
    np.testing.assert_array_equal(
        evidence.loc[0, ["difference", "low", "high", "p_value"]].to_numpy(),
        evidence.loc[1, ["difference", "low", "high", "p_value"]].to_numpy(),
    )


def test_incomplete_run_cannot_be_selected_from_a_profitable_prefix() -> None:
    # Given: one comparison stopped after favorable months.
    months = tuple(str(m) for m in pd.period_range("2000-01", periods=48, freq="M"))
    values = np.full((48, len(PRIMARY_IDS)), -0.01)
    values[:, 0] = 0.1
    completed = (False,) + (True,) * (len(PRIMARY_IDS) - 1)
    panel = ComparisonPanel(months, PRIMARY_IDS, values, completed)
    # When
    evidence = adjust_registered_family(synchronous_evidence(panel))
    # Then: no fake p=1 observation and no family shrinkage.
    assert np.isnan(evidence.loc[[0], "p_value"].to_numpy(dtype=float)).all()
    assert evidence.loc[0, "adjustment_input"] == 1.0
    assert len(evidence) == 57
    assert not evidence.statistical_improvement.any()


def test_constant_positive_effect_survives_fixed_family_correction() -> None:
    # Given: all comparisons have the same positive effect every month.
    months = tuple(str(m) for m in pd.period_range("2000-01", periods=48, freq="M"))
    panel = ComparisonPanel(
        months, PRIMARY_IDS, np.full((48, 57), 0.01), (True,) * 57,
    )
    # When
    result = adjust_registered_family(synchronous_evidence(panel))
    # Then
    assert result.p_value.to_numpy() == pytest.approx(np.full(57, 1 / 2001))
    assert result.p_holm.to_numpy() == pytest.approx(np.full(57, 57 / 2001))
    assert result.statistical_improvement.all()


def test_missing_calendar_month_is_not_silently_compacted() -> None:
    # Given
    months = tuple(str(m) for m in pd.period_range("2000-01", periods=49, freq="M") if str(m) != "2001-01")
    panel = ComparisonPanel(months, ("a",), np.ones((48, 1)), (True,))
    # When / Then
    with pytest.raises(InferenceInputError):
        _ = synchronous_evidence(panel)
