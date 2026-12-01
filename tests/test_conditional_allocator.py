import numpy as np
import pandas as pd
import pytest

from omq.research.conditional_inputs import HoldingPanel
from omq.research.conditional_moments import (
    HistoryWindow,
    Moments,
    conditional_moments,
    matured_window,
    unconditional_moments,
)
from omq.strategies.conditional_allocator import (
    ASSETS,
    AllocationProblem,
    bil_target,
    optimize,
)


def _problem(*, qld_eligible: bool) -> AllocationProblem:
    # Given: QLD has the highest expected return and risk is nonbinding.
    expected = np.array([0.01, 0.002, 0.001, 0.03])
    covariance = np.diag(np.full(len(ASSETS), 0.0001))
    return AllocationProblem(
        expected, covariance, 0.03, bil_target(), qld_eligible
    )


def test_real_solver_respects_all_constraints() -> None:
    # When
    result = optimize(_problem(qld_eligible=True))

    # Then
    weights = result.weights
    assert result.forecast_risk <= result.risk_cap + 1e-9
    assert weights.sum() == pytest.approx(1.0)
    assert np.all(weights >= -1e-10)
    assert weights[ASSETS.index("QLD")] <= 0.5 + 1e-9
    assert weights[ASSETS.index("QQQ")] + 2 * weights[ASSETS.index("QLD")] <= 1.5 + 1e-9
    assert result.target_change == pytest.approx(np.abs(weights - bil_target()).sum())


def test_qld_is_exactly_zero_before_eligibility_and_used_after() -> None:
    # When
    before = optimize(_problem(qld_eligible=False))
    after = optimize(_problem(qld_eligible=True))

    # Then
    qld = ASSETS.index("QLD")
    assert before.weights[qld] == 0.0
    assert after.weights[qld] > 0.0


def test_matured_window_excludes_current_and_future_label_ends() -> None:
    # Given
    funding = pd.date_range(
        "2000-01-01", periods=6, freq="MS", tz="Asia/Seoul"
    ) + pd.Timedelta(hours=9)
    months = pd.period_range("2000-01", periods=6, freq="M")
    label_end = pd.DatetimeIndex([
        funding[1] - pd.Timedelta(days=1),
        funding[2] - pd.Timedelta(days=1),
        funding[3] - pd.Timedelta(days=1),
        funding[4],
        funding[5],
        pd.NaT,
    ])
    returns = pd.DataFrame(
        np.arange(30, dtype=float).reshape(6, 5) / 100,
        index=months,
        columns=["SPY", "QQQ", "GLD", "BIL", "QLD"],
    )
    panel = HoldingPanel(funding, funding, label_end, returns)
    probabilities = pd.DataFrame(
        np.tile([0.6, 0.4], (6, 1)),
        index=months,
        columns=["state_0", "state_1"],
    )

    # When
    original = matured_window(panel, probabilities, funding[4], observations=3)
    returns.iloc[3:] = 999.0
    mutated = matured_window(panel, probabilities, funding[4], observations=3)

    # Then
    assert original.returns.index.tolist() == months[:3].tolist()
    pd.testing.assert_frame_equal(original.returns, mutated.returns)


def test_mixture_covariance_includes_between_state_means() -> None:
    # Given: each state is internally constant but their means differ.
    returns = pd.DataFrame(
        [[-1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        columns=["risky", "BIL"],
    )
    probabilities = pd.DataFrame(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
        columns=["state_0", "state_1"],
    )
    history = HistoryWindow(returns, probabilities)
    zero = Moments(np.zeros(2), np.zeros((2, 2)))

    # When
    estimate = conditional_moments(
        history, np.array([0.5, 0.5]), zero, shrinkage_observations=0
    )

    # Then
    assert estimate.mixture.mean == pytest.approx([0.0, 0.0])
    np.testing.assert_allclose(
        estimate.mixture.covariance, [[1.0, 0.0], [0.0, 0.0]]
    )


def test_identical_state_information_matches_unconditional_baseline() -> None:
    # Given: centered, orthogonal asset returns and uninformative state probabilities.
    returns = pd.DataFrame(
        [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]],
        columns=["risky", "BIL"],
    )
    probabilities = pd.DataFrame(
        np.full((4, 2), 0.5),
        columns=["state_0", "state_1"],
    )
    history = HistoryWindow(returns, probabilities)
    baseline = unconditional_moments(returns)

    # When
    estimate = conditional_moments(
        history, np.array([0.2, 0.8]), baseline
    )

    # Then
    assert estimate.mixture.mean == pytest.approx(baseline.mean)
    assert estimate.mixture.covariance == pytest.approx(baseline.covariance)
