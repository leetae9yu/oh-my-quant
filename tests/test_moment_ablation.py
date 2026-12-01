import numpy as np
import pandas as pd  # noqa: PANDAS_OK

from omq.research.conditional_inputs import HoldingPanel
from omq.research.conditional_moments import (
    HistoryWindow,
    conditional_moments,
    unconditional_moments,
)
from omq.research.moment_ablation import (
    CANDIDATES,
    crossed_moments,
    decision_probabilities,
    run_moment_ablation,
)


def _history() -> HistoryWindow:
    returns = pd.DataFrame(
        {
            "SPY": [-0.04, -0.02, 0.03, 0.05, -0.03, -0.01, 0.04, 0.06],
            "QQQ": [-0.08, -0.04, 0.05, 0.09, -0.06, -0.02, 0.07, 0.11],
            "GLD": [0.03, 0.02, -0.01, -0.02, 0.04, 0.01, -0.02, -0.03],
            "BIL": [0.002] * 8,
            "QLD": [-0.16, -0.08, 0.10, 0.18, -0.12, -0.04, 0.14, 0.22],
        }
    )
    probabilities = pd.DataFrame(
        [
            [0.85, 0.05, 0.05, 0.05],
            [0.75, 0.10, 0.10, 0.05],
            [0.05, 0.80, 0.10, 0.05],
            [0.05, 0.75, 0.15, 0.05],
            [0.10, 0.05, 0.80, 0.05],
            [0.15, 0.05, 0.75, 0.05],
            [0.05, 0.10, 0.05, 0.80],
            [0.05, 0.15, 0.05, 0.75],
        ],
        columns=[f"state_{state}" for state in range(4)],
    )
    return HistoryWindow(returns, probabilities)


def _panel() -> tuple[HoldingPanel, pd.DataFrame]:
    months = pd.period_range("1989-01", "2006-08", freq="M")
    funding = pd.date_range(
        "1989-01-01",
        periods=len(months),
        freq="MS",
        tz="Asia/Seoul",
    ) + pd.Timedelta(hours=9)
    phase = np.arange(len(months), dtype=float)
    returns = pd.DataFrame(
        {
            "SPY": 0.006 + 0.035 * np.sin(phase / 4),
            "QQQ": 0.009 + 0.055 * np.sin(phase / 4 + 0.3),
            "GLD": 0.003 + 0.025 * np.cos(phase / 5),
            "BIL": np.full(len(months), 0.002),
            "QLD": 0.016 + 0.11 * np.sin(phase / 4 + 0.3),
        },
        index=months,
    )
    probabilities = np.column_stack(
        [
            0.25 + 0.08 * np.sin(phase / 7),
            0.25 + 0.06 * np.cos(phase / 9),
            0.25 - 0.05 * np.sin(phase / 8),
            np.ones(len(months)),
        ]
    )
    probabilities[:, 3] = 1.0 - probabilities[:, :3].sum(axis=1)
    probability_frame = pd.DataFrame(
        probabilities,
        index=months,
        columns=[f"state_{state}" for state in range(4)],
    )
    panel = HoldingPanel(
        funding=funding,
        execution=funding + pd.Timedelta(days=1),
        label_end=funding + pd.Timedelta(days=10),
        returns=returns,
    )
    return panel, probability_frame


def test_crossed_candidates_use_the_preregistered_inputs() -> None:
    # Given
    history = _history()
    current = np.array([0.05, 0.10, 0.15, 0.70])

    # When
    crossed = crossed_moments(history, current)
    selected = {candidate: crossed.select(candidate) for candidate in CANDIDATES}

    # Then
    np.testing.assert_allclose(selected["M00"].mean, crossed.uniform.mixture.mean)
    np.testing.assert_allclose(
        selected["M00"].covariance,
        crossed.uniform.mixture.covariance,
    )
    np.testing.assert_allclose(selected["M01"].mean, crossed.uniform.mixture.mean)
    np.testing.assert_allclose(
        selected["M01"].covariance,
        crossed.conditional.mixture.covariance,
    )
    np.testing.assert_allclose(
        selected["M10"].mean,
        crossed.conditional.mixture.mean,
    )
    np.testing.assert_allclose(
        selected["M10"].covariance,
        crossed.uniform.mixture.covariance,
    )
    np.testing.assert_allclose(
        selected["M11"].mean,
        crossed.conditional.mixture.mean,
    )
    np.testing.assert_allclose(
        selected["M11"].covariance,
        crossed.conditional.mixture.covariance,
    )


def test_controls_match_their_original_estimators() -> None:
    # Given
    history = _history()
    current = np.array([0.05, 0.10, 0.15, 0.70])
    baseline = unconditional_moments(history.returns)
    uniform_history = HistoryWindow(
        history.returns,
        pd.DataFrame(
            0.25,
            index=history.returns.index,
            columns=history.probabilities.columns,
        ),
    )

    # When
    crossed = crossed_moments(history, current)
    b2 = conditional_moments(
        uniform_history,
        np.full(4, 0.25),
        baseline,
    ).mixture
    b1 = conditional_moments(history, current, baseline).mixture

    # Then
    np.testing.assert_allclose(crossed.select("M00").mean, b2.mean)
    np.testing.assert_allclose(crossed.select("M00").covariance, b2.covariance)
    np.testing.assert_allclose(crossed.select("M11").mean, b1.mean)
    np.testing.assert_allclose(crossed.select("M11").covariance, b1.covariance)


def test_decision_probabilities_exclude_same_time_weekly_close() -> None:
    # Given
    funding = pd.DatetimeIndex(["2000-02-01 09:00"], tz="Asia/Seoul")
    closes = pd.DatetimeIndex(
        ["2000-01-25 09:00", "2000-02-01 09:00"],
        tz="Asia/Seoul",
    )
    forward = np.array(
        [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1]]
    )

    # When
    result = decision_probabilities(funding, closes, forward)

    # Then
    np.testing.assert_allclose(
        result.iloc[0].to_numpy(dtype=float),
        np.asarray(forward[0], dtype=float),
    )


def test_schedules_are_causal_and_exclude_prelisting_qld() -> None:
    # Given
    panel, probabilities = _panel()
    changed_returns = panel.returns.copy()
    changed_returns.loc["2006-01":] = changed_returns.loc["2006-01":] * 7
    changed_panel = HoldingPanel(
        panel.funding,
        panel.execution,
        panel.label_end,
        changed_returns,
    )
    changed_probabilities = probabilities.copy()
    changed_probabilities.loc["2006-02":] = [0.05, 0.05, 0.05, 0.85]

    # When
    original = run_moment_ablation(panel, probabilities)
    changed = run_moment_ablation(changed_panel, changed_probabilities)

    # Then
    for candidate in CANDIDATES:
        assert original.schedules[candidate]["2006-01"] == (
            changed.schedules[candidate]["2006-01"]
        )
        assert all(
            weights["QLD"] == 0.0
            for month, weights in original.schedules[candidate].items()
            if month < "2006-07"
        )
