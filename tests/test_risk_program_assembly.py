import numpy as np
import pandas as pd
import pytest

from omq.research.risk_program_assembly import (
    CALENDAR, F_CALENDAR, PrimaryContrast, benchmark_contrasts, family_panel,
)
from omq.research.risk_program_inference import PRIMARY_IDS, InferenceInputError, synchronous_evidence


def contrasts() -> list[PrimaryContrast]:
    return [
        PrimaryContrast(name, pd.Series(0.01, index=F_CALENDAR if name.startswith("F") else CALENDAR), True)
        for name in PRIMARY_IDS
    ]


def test_family_preserves_the_missing_retail_prefix_and_all_57_members() -> None:
    # Given / When
    panel = family_panel(contrasts())
    # Then
    assert panel.improvements.shape == (312, 57)
    column = panel.identifiers.index("F1")
    assert np.isnan(panel.improvements[:101, column]).all()
    assert np.isfinite(panel.improvements[101:, column]).all()
    assert all(panel.completed)
    evidence = synchronous_evidence(panel)
    row = evidence.loc[evidence.comparison.eq("F1")].iloc[0]
    assert row.months == 211
    assert row.difference == pytest.approx(0.01)


def test_partial_primary_path_cannot_be_called_complete() -> None:
    # Given
    rows = contrasts()
    rows[0].improvement.iloc[-1] = np.nan
    # When / Then
    assert not family_panel(rows).completed[0]


def test_fabricated_early_retail_history_is_rejected() -> None:
    # Given
    rows = contrasts()
    index = next(i for i, row in enumerate(rows) if row.identifier == "F1")
    rows[index] = PrimaryContrast("F1", pd.Series(0.0, index=CALENDAR), True)
    # When / Then
    with pytest.raises(InferenceInputError):
        family_panel(rows)


def test_risk_loss_direction_is_negated_exactly_once() -> None:
    # Given: treatment loss is below the baseline.
    monthly = pd.DataFrame({
        "target": ["SPY"], "currency": ["KRW"], "treatment_model": ["ET94"],
        "month": ["2000-01"], "paired_loss": [-0.02],
    })
    # When
    result = benchmark_contrasts(monthly)
    # Then
    assert result[0].identifier == "R|SPY|KRW|ET94"
    assert result[0].improvement.iloc[0] == 0.02
