import numpy as np
import pandas as pd
import pytest

from omq.research.next_evaluation import EvidenceInputError, adjust_primary, return_evidence
from scripts.evaluate_next_experiments import economic_comparisons


@pytest.mark.parametrize(("gain", "expected"), [(0.01, 1 / 2001), (-0.01, 1.0)])
def test_return_advantage_uses_positive_one_sided_alternative(gain: float, expected: float) -> None:
    # Given
    differences = np.full(48, gain)
    # When
    evidence = return_evidence(differences)
    # Then
    assert evidence.difference == pytest.approx(gain)
    assert evidence.p_value == pytest.approx(expected)


def test_primary_family_preserves_all_three_hypotheses() -> None:
    # Given
    probabilities = np.array([0.04, 0.01, 0.03])
    # When
    adjusted = adjust_primary(probabilities)
    # Then
    np.testing.assert_allclose(adjusted, [0.06, 0.03, 0.06])


def test_missing_month_is_not_silently_removed() -> None:
    # Given
    differences = np.full(48, 0.01)
    differences[10] = np.nan
    # When / Then
    with pytest.raises(EvidenceInputError):
        _ = return_evidence(differences)


def test_economic_improvement_cannot_hide_a_single_worse_risk() -> None:
    # Given: K1 earns more but has higher volatility; M01 improves on M00 but not M11.
    rows: list[dict[str, str | float]] = []
    for cohort in ("estimated_2000", "actual_2007"):
        for name in ("M00", "M01", "M10", "M11", "K0", "K1", "V0", "V1", "V2"):
            rows.append({
                "cohort": cohort, "candidate": name, "accounting": "taxed",
                "xirr": 0.11 if name in ("M01", "K1", "V2") else 0.10,
                "vol": {"M01": 0.19, "M11": 0.18, "K1": 0.21}.get(name, 0.20),
                "mdd": -0.30, "cvar95": -0.03,
            })
    # When
    comparison = economic_comparisons(pd.DataFrame(rows))
    # Then
    assert comparison.loc[comparison.family == "H1", "dominates"].all()
    assert not comparison.loc[comparison.family == "H1_mean_removal", "dominates"].any()
    assert not comparison.loc[comparison.family == "H2", "dominates"].any()
    assert comparison.loc[comparison.family == "H3", "dominates"].all()
