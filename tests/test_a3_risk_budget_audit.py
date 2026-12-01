import numpy as np
import pytest

from scripts.audit_a3_risk_budgets import budget_metrics


def test_es_and_sigma_budgets_are_not_equivalent() -> None:
    # Given: the same holdings satisfy sigma but violate ES.
    weights = np.array([0.25, 0.5, 0, 0.25])
    covariance = np.diag([0.01, 0.04, 0.09, 0])
    scenarios = np.tile([-0.1, -0.2, -0.3, 0], (120, 1))
    # When
    result = budget_metrics(weights, covariance, scenarios, np.array([0.12, 0.10]))
    # Then
    assert result["sigma_to_cap"] == pytest.approx(np.sqrt(0.010625) / 0.12)
    assert result["es_to_cap"] == pytest.approx(1.25)
    assert not result["sigma_exceedance"]
    assert result["es_exceedance"]


def test_executed_cash_is_not_reallocated_to_securities_in_the_audit() -> None:
    # Given: only 40% of NAV is invested, including 10% BIL.
    weights = np.array([0.1, 0.2, 0, 0.1])
    # When
    result = budget_metrics(
        weights, np.diag([0.01, 0.04, 0.09, 0]),
        np.tile([-0.1, -0.2, -0.3, 0], (120, 1)), np.array([0.12, 0.10]),
    )
    # Then: normalizing security weights to 100% would give ES/cap=1.25.
    assert result["risky_weight"] == pytest.approx(0.3)
    assert result["bil_weight"] == pytest.approx(0.1)
    assert result["cash_receivables_weight"] == pytest.approx(0.6)
    assert result["es_to_cap"] == pytest.approx(0.5)
