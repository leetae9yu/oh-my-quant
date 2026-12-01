import numpy as np
import pandas as pd
import pytest

from omq.research.joint_crash import (
    FEATURES,
    JointCrashSpec,
    build_forecasts,
    build_hysteresis_schedules,
    design_matrix,
    matured_frequency,
    nested_select_c,
    select_one_se,
)
from omq.research.joint_design import fit_ridge
from scripts import prepare_joint_crash


def _monthly_inputs() -> tuple[pd.DataFrame, pd.Series]:
    months = pd.period_range("1973-01", "1985-12", freq="M")
    step = np.arange(len(months), dtype=float)
    indicators = pd.DataFrame(
        {
            name: (
                np.sin(step / (5 + column))
                + np.cos(step / (11 + column))
                + step * (column + 1) / 10_000
            )
            for column, name in enumerate(FEATURES)
        },
        index=months,
    )
    event = pd.Series(
        ((step.astype(int) % 11 == 0) | (step.astype(int) % 17 == 0)).astype(float),
        index=months,
    )
    return indicators, event


def _small_spec() -> JointCrashSpec:
    return JointCrashSpec(
        first_forecast=pd.Period("1984-01", "M"),
        last_forecast=pd.Period("1985-12", "M"),
        min_train=72,
    )


def test_hierarchical_design_has_eight_main_and_twenty_eight_products() -> None:
    # Given: one complete row of the eight frozen A indicators.
    indicators, _ = _monthly_inputs()

    # When: additive and interaction designs are built.
    additive = design_matrix(indicators.iloc[:1], "A0_additive")
    interactions = design_matrix(indicators.iloc[:1], "A1_interactions")

    # Then: A1 retains all main effects and adds each pair exactly once.
    assert additive.shape[1] == 8
    assert interactions.shape[1] == 36
    assert interactions.columns[:8].tolist() == list(FEATURES)
    assert interactions["vol_63*dd_252"].iloc[0] == pytest.approx(
        additive["vol_63"].iloc[0] * additive["dd_252"].iloc[0],
    )


def test_one_se_selects_strongest_regularization_inside_best_error_band() -> None:
    # Given: C=0.1 has the best mean, but C=0.01 lies within its fold standard error.
    losses = np.array(
        [
            [0.19, 0.19, 0.19],
            [0.16, 0.20, 0.18],
            [0.15, 0.24, 0.20],
        ],
    )

    # When: the frozen one-SE rule is applied.
    chosen = select_one_se((0.01, 0.1, 1.0), losses)

    # Then: the smallest C, hence strongest ridge, wins inside the band.
    assert chosen == 0.01


def test_nested_first_fold_excludes_four_month_embargo_labels() -> None:
    # Given: labels mutated only inside the first fold's four-month embargo.
    indicators, event = _monthly_inputs()
    cutoff = pd.Period("1983-09", "M")
    spec = _small_spec()
    _, original = nested_select_c(indicators, event, cutoff, "A0_additive", spec)
    first_validation = pd.Period(str(original.loc[0, "validation_first"]), "M")
    mutated = event.copy()
    embargo = pd.period_range(first_validation - 3, first_validation - 1, freq="M")
    mutated.loc[embargo] = 1 - mutated.loc[embargo]

    # When: nested selection is repeated after the forbidden-label mutation.
    _, revised = nested_select_c(indicators, mutated, cutoff, "A0_additive", spec)

    # Then: fold zero is unchanged and its observed train cutoff proves the embargo.
    pd.testing.assert_series_equal(
        original.loc[original["fold"] == 0, "brier"].reset_index(drop=True),
        revised.loc[revised["fold"] == 0, "brier"].reset_index(drop=True),
    )
    train_last = pd.Period(str(original.loc[0, "train_last"]), "M")
    assert train_last <= first_validation - spec.lag_months


def test_scaling_fit_ignores_mutated_forecast_query_row() -> None:
    # Given: a January query mutation after all January training rows.
    indicators, event = _monthly_inputs()
    spec = _small_spec()
    original, _ = build_forecasts(indicators, event, spec)
    mutated = indicators.copy()
    mutated.loc[pd.Period("1984-01", "M"), :] = 1_000_000

    # When: the same annual forecast procedure is rerun.
    revised, _ = build_forecasts(mutated, event, spec)

    # Then: only that query changes; training scaling cannot absorb the query row.
    for model in ("A0_additive", "A1_interactions", "trend"):
        assert revised.loc[0, model] != pytest.approx(original.loc[0, model])
        np.testing.assert_allclose(
            revised.loc[1:11, model],
            original.loc[1:11, model],
            rtol=0,
            atol=1e-12,
        )


def test_fit_ridge_standardizes_interactions_from_training_rows_only() -> None:
    # Given: a fitted A1 design and a held-out extreme interaction row.
    indicators, event = _monthly_inputs()
    training = design_matrix(indicators.iloc[:80], "A1_interactions")
    fitted = fit_ridge(training, event.iloc[:80], 0.1)
    held_out = design_matrix(indicators.iloc[[80]].mul(10_000), "A1_interactions")

    # When: the held-out probability is requested.
    _ = fitted.predict(held_out)

    # Then: scaler moments remain exactly those of the training design.
    np.testing.assert_allclose(
        np.asarray(fitted.scaler.mean_, dtype=float),
        training.loc[:, list(FEATURES)].to_numpy(dtype=float).mean(axis=0),
    )


def test_interactions_are_formed_after_centering_the_main_effects() -> None:
    # Given: an arbitrary change of feature origins, with identical information.
    indicators, event = _monthly_inputs()
    shifted = indicators + pd.Series(np.arange(8) * 20 + 1000, index=list(FEATURES))
    original_design = design_matrix(indicators, "A1_interactions")
    shifted_design = design_matrix(shifted, "A1_interactions")
    # When: ridge models use the registered standardized-main-effect products.
    original = fit_ridge(original_design.iloc[:100], event.iloc[:100], 0.1)
    changed = fit_ridge(shifted_design.iloc[:100], event.iloc[:100], 0.1)
    # Then: centering before interactions makes the predictions origin-invariant.
    np.testing.assert_allclose(
        original.predict(original_design.iloc[100:]),
        changed.predict(shifted_design.iloc[100:]),
        atol=1e-8, rtol=0,
    )


def test_frequency_uses_all_matured_labels_not_feature_complete_rows() -> None:
    # Given: a matured positive label whose corresponding features could be missing.
    _, event = _monthly_inputs()
    forecast_month = pd.PeriodIndex([pd.Period("1984-01", "M")])
    matured = event.loc[event.index <= forecast_month[0] - 4]

    # When: unconditional event frequency is calculated.
    frequency = matured_frequency(event, forecast_month, lag_months=4)

    # Then: every matured label contributes.
    assert frequency.iloc[0] == pytest.approx(float(matured.mean()))


def test_forecasts_include_last_unresolved_month_and_exact_output_schema() -> None:
    # Given: labels unresolved for the final four forecast months.
    indicators, event = _monthly_inputs()
    event.loc[pd.period_range("1985-09", "1985-12", freq="M")] = np.nan

    # When: forecasts are built through the frozen final month.
    forecasts, metadata = build_forecasts(indicators, event, _small_spec())

    # Then: every month remains, predictions exist, and the unresolved event stays missing.
    assert forecasts.columns.tolist() == [
        "month",
        "event",
        "A0_additive",
        "A1_interactions",
        "trend",
        "frequency",
    ]
    assert forecasts["month"].tolist() == [
        str(month) for month in pd.period_range("1984-01", "1985-12", freq="M")
    ]
    assert pd.isna(forecasts.iloc[-1]["event"])
    assert forecasts.iloc[-1][["A0_additive", "A1_interactions", "trend"]].notna().all()
    assert len(metadata) == 6


def test_hysteresis_schedule_uses_prior_month_signal_and_holds_middle_state() -> None:
    # Given: off, on, hold, and off signals at a fixed 20% frequency.
    signal_months = pd.period_range("1999-12", "2000-03", freq="M")
    forecasts = pd.DataFrame(
        {
            "month": signal_months.astype(str),
            "event": np.nan,
            "A0_additive": [0.1, 0.4, 0.25, 0.1],
            "A1_interactions": [0.1, 0.4, 0.25, 0.1],
            "trend": [0.1, 0.4, 0.25, 0.1],
            "frequency": 0.2,
        },
    )
    execution = pd.period_range("2000-01", "2000-04", freq="M")

    # When: post-gate target schedules are built.
    schedules = build_hysteresis_schedules(forecasts, execution)

    # Then: month-end t controls t+1 and the middle signal preserves defense.
    assert schedules["A0_additive"] == {
        "2000-01": {"QQQ": 1.0},
        "2000-02": {"GLD": 0.5, "BIL": 0.5},
        "2000-03": {"GLD": 0.5, "BIL": 0.5},
        "2000-04": {"QQQ": 1.0},
    }
    assert schedules["A1_interactions"] == schedules["A0_additive"]
    assert schedules["trend"] == schedules["A0_additive"]


def test_script_uses_frozen_features_dates_and_output_path() -> None:
    # Given/When: the executable A preparation constants are inspected.
    spec = prepare_joint_crash.SPEC

    # Then: Baa and CAPE are absent and the full requested horizon is fixed.
    assert FEATURES == (
        "vol_63",
        "dd_252",
        "mom_12_1",
        "trend_200",
        "term",
        "rate_shock",
        "sb_corr",
        "gold_trend",
    )
    assert spec == JointCrashSpec()
    assert prepare_joint_crash.FORECAST_PATH.as_posix().endswith(
        "data/processed/conditional_policy/a_forecasts.parquet",
    )
