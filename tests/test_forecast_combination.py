from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omq.research.forecast_combination import (
    CombinationSpec,
    common_scoring_frame,
    forecast_input_hash,
    forecast_spec_hash,
    matured_event_frequency,
    passes_all_six,
    write_schedule_if_passed,
)
from omq.research.paired_bootstrap import BootstrapSpec, circular_block_mean_ci
from scripts import check_forecast_combination
from scripts.run_routing_multi import INDICATORS


def _small_spec() -> CombinationSpec:
    return CombinationSpec(
        indicators=("alpha", "trend_200"),
        first_forecast=pd.Period("2000-01", "M"),
        min_train=2,
    )


def test_common_scoring_frame_requires_every_model_on_same_month() -> None:
    # Given: models with different feature-valid masks and one fully common month.
    months = pd.period_range("2000-01", periods=3, freq="M")
    forecasts = pd.DataFrame(
        {
            "p_alpha": [0.1, np.nan, 0.3],
            "p_trend_200": [np.nan, 0.2, 0.4],
            "combination_probability": [np.nan, np.nan, 0.35],
            "frequency": [0.2, 0.2, 0.2],
            "event": [0.0, 1.0, 0.0],
        },
        index=months,
    )

    # When: the preregistered common scoring mask is applied.
    common = common_scoring_frame(forecasts, _small_spec())

    # Then: neither feature-specific row leaks into the score.
    assert common.index.tolist() == [months[2]]
    assert common["combination_probability"].iloc[0] == pytest.approx(0.35)


def test_matured_frequency_ignores_labels_inside_four_month_delay() -> None:
    # Given: labels through June, with a June forecast allowed to know only through February.
    months = pd.period_range("2000-01", periods=6, freq="M")
    event = pd.Series([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=months)
    revised_future = event.copy()
    revised_future.loc[months[2:]] = 1.0

    # When: frequency is calculated for June under the fixed four-month delay.
    original = matured_event_frequency(event, months[-1:], lag_months=4)
    revised = matured_event_frequency(revised_future, months[-1:], lag_months=4)

    # Then: future labels do not change the all-event matured frequency.
    assert original.iloc[0] == pytest.approx(0.5)
    assert revised.iloc[0] == pytest.approx(original.iloc[0])


def test_circular_block_bootstrap_is_deterministic_for_paired_difference() -> None:
    # Given: candidate and benchmark losses observed on the same dependent months.
    candidate = np.array([0.01, 0.16, 0.04, 0.25, 0.09, 0.36] * 4)
    benchmark = np.array([0.04, 0.25, 0.09, 0.36, 0.16, 0.49] * 4)
    paired_difference = candidate - benchmark
    spec = BootstrapSpec(block_months=12, repetitions=2_000, seed=20_261_002)

    # When: the fixed bootstrap is run twice.
    first = circular_block_mean_ci(paired_difference, spec)
    second = circular_block_mean_ci(paired_difference, spec)

    # Then: paired resampling and the preregistered seed give identical diagnostics.
    assert first == second
    assert first[1] < 0


def test_one_non_strict_comparison_stops_schedule_write(tmp_path: Path) -> None:
    # Given: five strict wins and one equality/failure, plus an existing schedule artifact.
    metrics = pd.DataFrame(
        {
            "beats_frequency": [True, True, True],
            "beats_trend_200": [True, True, False],
        },
    )
    path = tmp_path / "combination_schedule.json"
    _ = path.write_text("unchanged\n")
    schedule = {"C1_equal_mean": {"2000-01": {"QQQ": 1.0}}}

    # When: the strict six-comparison publication gate is applied.
    written = write_schedule_if_passed(metrics, schedule, path)

    # Then: a stale successful schedule cannot remain eligible for replay.
    assert not passes_all_six(metrics)
    assert not written
    assert not path.exists()


def test_hashes_change_with_forecast_inputs_and_settings() -> None:
    # Given: a minimal monthly input and its fixed specification.
    months = pd.period_range("1999-01", periods=4, freq="M")
    indicators = pd.DataFrame(
        {"alpha": [1.0, 2.0, 3.0, 4.0], "trend_200": [0.1, 0.2, 0.3, 0.4]},
        index=months,
    )
    event = pd.Series([0.0, 1.0, 0.0, 1.0], index=months)
    spec = _small_spec()

    # When: one label and one fitting setting change independently.
    changed_event = event.copy()
    changed_event.iloc[-1] = 0.0
    changed_spec = replace(spec, min_train=3)

    # Then: input and specification validity hashes each invalidate their own change.
    assert forecast_input_hash(indicators, event, spec) != forecast_input_hash(
        indicators,
        changed_event,
        spec,
    )
    assert forecast_spec_hash(spec) != forecast_spec_hash(changed_spec)


def test_script_uses_exact_preregistered_models_and_periods() -> None:
    # Given: the executable C1 specification.
    spec = check_forecast_combination.SPEC
    periods = check_forecast_combination.PERIODS

    # When/Then: its machine-consumed settings match the frozen screen.
    assert spec.indicators == INDICATORS
    assert spec.lag_months == 4
    assert spec.min_train == 120
    assert check_forecast_combination.BOOTSTRAP == BootstrapSpec(
        block_months=12,
        repetitions=2_000,
        seed=20_261_002,
    )
    assert [(period.label, str(period.first), str(period.last)) for period in periods] == [
        ("DISCOVERY", "1985-01", "1999-12"),
        ("BLOCK_A", "2000-01", "2012-12"),
        ("BLOCK_B", "2013-01", "2025-09"),
    ]


def test_report_distinguishes_requested_period_from_observed_coverage() -> None:
    from omq.research.forecast_combination import EvaluationPeriod, evaluate_combination

    # Given: one complete model month and one month with an unavailable indicator.
    months = pd.period_range("2000-01", periods=2, freq="M")
    forecasts = pd.DataFrame({
        "p_alpha": [0.1, np.nan], "p_trend_200": [0.2, 0.2],
        "combination_probability": [0.15, np.nan], "frequency": [0.3, 0.3],
        "event": [0.0, 1.0],
    }, index=months)
    period = EvaluationPeriod("test", months[0], months[-1])

    # When: missing months are excluded under the common-mask rule.
    metrics = evaluate_combination(forecasts, _small_spec(), (period,), BootstrapSpec())

    # Then: a declared end date cannot masquerade as observed coverage.
    assert metrics.loc[0, "last"] == "2000-02"
    assert metrics.loc[0, "observed_last"] == "2000-01"
    assert metrics.loc[0, "missing_months"] == 1
