import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import pytest

from omq.research.conditional_moments import unconditional_moments
from omq.research.risk_program_inputs import (
    ASSETS,
    RiskProgramInput,
    RiskProgramInputCache,
    SpyRiskCaps,
)
from omq.research.risk_program_scenarios import (
    empirical_es_loss,
    gaussian_scenarios,
    moment_match,
)
from omq.strategies.risk_program_allocation import (
    POLICIES,
    SchedulePreparationSuccess,
    prepare_schedules,
)
from omq.strategies.risk_program_controls import (
    B2State,
    advance_b2,
    bootstrap_mean_covariance,
)
from omq.strategies.risk_program_distribution import (
    AllocationInfeasible,
    AllocationRequest,
    bil_target,
    variance_allocate,
)


def _record(*, month: str = "2020-01") -> RiskProgramInput:
    generator = np.random.default_rng(20261003)
    covariance = np.array([
        [0.0016, 0.0011, -0.0002, 0.00002],
        [0.0011, 0.0025, -0.0001, 0.00003],
        [-0.0002, -0.0001, 0.0009, 0.00001],
        [0.00002, 0.00003, 0.00001, 0.000004],
    ])
    origin = generator.multivariate_normal(np.zeros(4), covariance, size=120)
    origin += np.array([0.009, 0.012, 0.006, 0.001])
    origin[-12:, 0] = 0.012
    origin[-12:, 1] = -0.015
    origin[-12:, 2] = 0.008
    origin[-12:, 3] = 0.001
    frame = pd.DataFrame(origin, columns=list(ASSETS))
    moments = unconditional_moments(frame)
    empirical = moment_match(origin, moments.mean, moments.covariance)
    gaussian = gaussian_scenarios(
        120,
        moments.mean,
        moments.covariance,
        seed=12345,
    )
    funding = pd.Timestamp(f"{month}-02 09:00", tz="Asia/Seoul")
    label_ends = pd.date_range(
        funding - pd.DateOffset(months=120),
        periods=120,
        freq="MS",
        tz="Asia/Seoul",
    ) - pd.Timedelta(days=2)
    quotes = tuple(
        (value - pd.Timedelta(days=1)).isoformat() for value in label_ends
    )
    return RiskProgramInput(
        month,
        funding,
        label_ends[-1],
        moments.mean,
        moments.covariance,
        origin,
        np.linspace(-0.01, 0.01, 120),
        moments.mean,
        moments.covariance,
        empirical,
        empirical,
        gaussian,
        SpyRiskCaps(
            0.9 * float(np.std(origin[:, 0], ddof=1)),
            0.9 * empirical_es_loss(origin[:, 0]),
            0.9 * float(np.std(origin[:, 0], ddof=1)),
            0.9 * empirical_es_loss(origin[:, 0]),
        ),
        tuple(value.isoformat() for value in label_ends),
        quotes,
        quotes,
        12345,
    )


def test_all_twelve_policies_prepare_independent_four_asset_schedules() -> None:
    # Given
    record = _record()
    cache = RiskProgramInputCache(
        ASSETS,
        np.array([0.5, 0.5, 0.5]),
        (record,),
    )

    # When
    outcome = prepare_schedules(cache)

    # Then
    assert isinstance(outcome, SchedulePreparationSuccess)
    assert tuple(outcome.schedules) == POLICIES
    for policy in POLICIES:
        weights = outcome.schedules[policy][record.decision_month]
        assert tuple(weights) == ASSETS
        assert sum(weights.values()) == pytest.approx(1.0)
        assert min(weights.values()) >= -1e-9
        diagnostic = next(row for row in outcome.diagnostics if row.policy == policy)
        expected_change = np.abs(
            np.array(list(weights.values())) - bil_target()
        ).sum()
        assert diagnostic.target_change == pytest.approx(expected_change)
    assert outcome.schedules["A2_trend"][record.decision_month]["QQQ"] == 0
    for asset in ASSETS[:3]:
        assert outcome.schedules["A2_static"][record.decision_month][asset] == pytest.approx(
            0.5 * outcome.schedules["A1_full"][record.decision_month][asset]
        )
    assert outcome.schedules["A1_diag"][record.decision_month] != (
        outcome.schedules["A1_full"][record.decision_month]
    )


def test_bootstrap_and_scenario_diagnostics_preserve_fixed_contracts() -> None:
    # Given
    record = _record()
    cache = RiskProgramInputCache(ASSETS, np.ones(3), (record,))

    # When
    outcome = prepare_schedules(cache)

    # Then
    assert isinstance(outcome, SchedulePreparationSuccess)
    uncertain = next(
        row for row in outcome.diagnostics if row.policy == "B1_uncertain"
    )
    assert uncertain.bootstrap_mean_covariance is not None
    np.testing.assert_array_equal(
        uncertain.bootstrap_mean_covariance,
        bootstrap_mean_covariance(record.historical_usd120x4, record.decision_month),
    )
    assert float(np.trace(uncertain.bootstrap_mean_covariance)) > 0
    for policy in ("B3_gauss", "B3_empirical"):
        diagnostic = next(row for row in outcome.diagnostics if row.policy == policy)
        assert diagnostic.scenario_mean_error is not None
        assert diagnostic.scenario_mean_error < 1e-10
        assert diagnostic.scenario_covariance_error is not None
        assert diagnostic.scenario_covariance_error < 1e-10


def test_cusum_alarm_starts_twelve_decision_adaptive_episode() -> None:
    # Given
    record = _record(month="2020-02")
    state = B2State(
        cusum=7.9,
        episode_remaining=0,
        label_end_cutoff="2019-12-01T00:00:00+09:00",
        forecast_mean=0.0,
        forecast_variance=0.000001,
    )

    # When
    advanced, alarm = advance_b2(state, record)

    # Then
    assert alarm
    assert advanced.cusum == 0
    assert advanced.episode_remaining == 11


def test_variance_infeasibility_is_typed_and_dated_without_relaxation() -> None:
    # Given
    covariance = np.diag([0.01, 0.01, 0.01, 0.0004])
    request = AllocationRequest(
        "2020-03",
        "B1_plugin",
        np.array([0.01, 0.01, 0.01, 0.001]),
        bil_target(),
        0.001,
        covariance=covariance,
    )

    # When
    outcome = variance_allocate(request)

    # Then
    assert isinstance(outcome, AllocationInfeasible)
    assert outcome.decision_month == "2020-03"
    assert outcome.policy == "B1_plugin"
    assert outcome.risk_cap == 0.001
    assert outcome.constraint == "variance"


def test_fully_open_trend_gates_do_not_create_negative_roundoff_cash(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: a valid solver simplex whose floating sum is one ulp above one.
    record = _record()
    history = record.historical_usd120x4.copy()
    history[-12:, :3] = 0.01
    record = replace(
        record, historical_usd120x4=history,
        spy_risk_caps=replace(record.spy_risk_caps, usd_volatility=1.0),
    )
    risky = np.array([0.37977910391727265, 0.2012949898159317, 0.41892590626679577, 0.0])
    monkeypatch.setattr(
        "omq.strategies.risk_program_allocation.erc_weights",
        lambda covariance, *, diagonal: risky.copy(),
    )
    # When
    result = prepare_schedules(RiskProgramInputCache(ASSETS, np.ones(3), (record,)))
    # Then: the actual native ledger rejects any negative target, including one ulp.
    assert isinstance(result, SchedulePreparationSuccess)
    weights = result.schedules["A2_trend"][record.decision_month]
    assert weights["BIL"] >= 0
    assert sum(weights.values()) == pytest.approx(1)
from dataclasses import replace
