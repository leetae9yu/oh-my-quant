import numpy as np
import pandas as pd
import pytest

from omq.research.risk_joint_moments import joint_moment_forecasts
from omq.research.risk_program_inputs import ASSETS
from omq.research.risk_scores import multivariate_qlike, qlike


def test_diagonal_joint_score_equals_sum_of_scalar_moment_scores() -> None:
    # Given
    observation = np.array([0.01, -0.02, 0.03, 0.0001])
    mean = np.array([0.001, 0.002, 0.0, 0.0002])
    variance = np.array([0.01, 0.02, 0.03, 0.00001])
    # When / Then
    assert multivariate_qlike(observation, mean, np.diag(variance)) == pytest.approx(
        sum(qlike(float(y), float(mu), float(v)) for y, mu, v in zip(observation, mean, variance, strict=True))
    )


def test_future_values_cannot_change_issued_covariance_forecasts() -> None:
    # Given
    dates = pd.bdate_range("1998-01-01", periods=530, tz="Asia/Seoul")
    values = np.random.default_rng(42).normal(size=(530, 4)) * [0.01, 0.015, 0.012, 0.0001]
    frame = pd.DataFrame(values, index=dates, columns=ASSETS)
    changed = frame.copy()
    changed.iloc[521:] += 0.5
    # When
    original = joint_moment_forecasts(frame, "USD")
    perturbed = joint_moment_forecasts(changed, "USD")
    columns = ["origin", "model", "horizon", "mean", "covariance"]
    # Then
    pd.testing.assert_frame_equal(
        original.loc[original.origin <= dates[520], columns].reset_index(drop=True),
        perturbed.loc[perturbed.origin <= dates[520], columns].reset_index(drop=True),
    )
    first = original.loc[(original.origin == dates[503]) & (original.model == "N252_full") & (original.horizon == 1)].iloc[0]
    np.testing.assert_allclose(np.array(first.covariance).reshape(4, 4), np.cov(values[252:504], rowvar=False, ddof=1))
    assert original.loc[original.label_end.isna(), "score"].isna().all()
