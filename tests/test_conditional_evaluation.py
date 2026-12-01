import numpy as np
import pandas as pd
import pytest

from omq.research.conditional_evaluation import paired_evidence, stage_decisions


def test_centered_bootstrap_has_correct_one_sided_direction() -> None:
    # Given: treatment loss is smaller by the same amount on every month.
    losses = np.full(48, -0.01)
    # When
    result = paired_evidence(losses)
    # Then
    assert result.difference == pytest.approx(-0.01)
    assert result.high == pytest.approx(-0.01)
    assert result.p_value == pytest.approx(1 / 2001)


def test_worse_treatment_cannot_pass_one_sided_test() -> None:
    # Given
    losses = np.full(48, 0.01)
    # When
    result = paired_evidence(losses)
    # Then
    assert result.p_value == 1


def test_family_adjustment_keeps_both_registered_treatments() -> None:
    # Given: unadjusted p-values would pass individually.
    primary = pd.DataFrame({
        "family": ["A", "C"], "p_value": [0.03, 0.04],
        "difference": [-0.1, -0.2], "block_consistency": [True, True],
        "useful_vs_baseline": [True, True],
    })
    # When
    result = stage_decisions(primary)
    # Then: the fixed family cannot silently shrink to whichever looks best.
    assert result["p_holm"].tolist() == pytest.approx([0.06, 0.06])
    assert not result["pass"].any()
