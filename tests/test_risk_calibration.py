import numpy as np
import pytest

from omq.research.risk_calibration import (
    coverage_diagnostics,
    es_calibration_moment,
    nonoverlap_sensitivity,
)


def test_ties_report_strict_and_inclusive_exception_rates() -> None:
    # Given
    y = np.array([-2.0, -1.0, 0.0, 1.0])
    q = np.array([-1.0, -1.0, -1.0, -1.0])

    # When
    result = coverage_diagnostics(y, q, 0.05)

    # Then
    assert result.exceptions_strict == 1
    assert result.exceptions_inclusive == 2
    assert result.ties == 1
    assert result.exception_rate_strict == 0.25
    assert result.exception_rate_inclusive == 0.5
    assert result.ties_present


def test_christoffersen_independence_detects_clustered_exceptions() -> None:
    # Given: both paths have five exceptions in one hundred observations.
    spread = np.zeros(100, dtype=bool)
    spread[[9, 29, 49, 69, 89]] = True
    clustered = np.zeros(100, dtype=bool)
    clustered[40:45] = True
    q = np.zeros(100)

    # When
    spread_result = coverage_diagnostics(np.where(spread, -1.0, 1.0), q, 0.05)
    clustered_result = coverage_diagnostics(
        np.where(clustered, -1.0, 1.0), q, 0.05
    )

    # Then
    assert spread_result.kupiec_lr == pytest.approx(clustered_result.kupiec_lr)
    assert clustered_result.independence_lr > spread_result.independence_lr
    assert clustered_result.transitions_11 == 4


@pytest.mark.parametrize("value", [1.0, -1.0])
def test_lr_statistics_remain_finite_at_zero_count_boundaries(value: float) -> None:
    # Given: either zero or all observations are exceptions.
    y = np.full(40, value)
    q = np.zeros(40)

    # When
    result = coverage_diagnostics(y, q, 0.05)

    # Then
    assert np.isfinite(result.kupiec_lr)
    assert np.isfinite(result.independence_lr)
    assert np.isfinite(result.conditional_coverage_lr)
    assert result.sparse_counts


def test_es_calibration_moment_uses_registered_tail_identity() -> None:
    # Given
    y = np.array([-2.0, 0.0])
    q = np.array([-1.0, -1.0])
    e = np.array([-3.0, -3.0])

    # When
    moment = es_calibration_moment(y, q, e, 0.25)

    # Then
    assert moment == pytest.approx(0.0)


def test_twenty_one_day_sensitivity_keeps_first_origin_primary() -> None:
    # Given: only offset 20 has exceptions.
    y = np.ones(63)
    q = np.zeros(63)
    y[20::21] = -1.0

    # When
    result = nonoverlap_sensitivity(y, q, 21)

    # Then
    assert result.primary_offset == 0
    assert result.primary_rate == 0.0
    assert len(result.offset_rates) == 21
    assert result.minimum_rate == 0.0
    assert result.maximum_rate == 1.0
