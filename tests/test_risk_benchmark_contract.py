import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.research.risk_calibration import coverage_diagnostics
from omq.research.risk_forecasts import ForecastRequest, forecast_target
from scripts.run_risk_benchmark import _calibration_aggregates


def test_overlapping_horizon_does_not_enter_bernoulli_tests_as_independent() -> None:
    # Given: 42 consecutive, overlapping 21-session forecasts.
    dates = kst_closes(pd.bdate_range("2020-01-02", periods=63))
    frame = pd.DataFrame({
        "target": "QQQ", "currency": "USD", "model": "N252", "horizon": 21,
        "alpha": 0.05, "origin": dates[:42], "label_end": dates[21:],
        "origin_index": np.arange(42),
        "y": np.tile([-0.1, 0.1], 21), "q": -0.05, "e": -0.12,
    })
    # When
    result = _calibration_aggregates(frame)
    # Then: only origins 0 and 21 belong to the primary nonoverlapping sequence.
    assert result.loc[result.era == "full", "observations"].iloc[0] == 2


def test_quantile_atoms_do_not_receive_continuous_bernoulli_p_values() -> None:
    # Given: many exact quantile ties violate the continuous-quantile convention.
    y = np.array([-1.0] * 20 + [0.0] * 80)
    q = np.zeros(100)
    # When
    result = coverage_diagnostics(y, q, 0.05)
    # Then: retain counts/LR diagnostics but do not claim a valid continuous-null p.
    assert result.ties == 80
    assert np.isnan(result.kupiec_p_value)
    assert np.isnan(result.conditional_coverage_p_value)


def test_empirical_distribution_variance_uses_its_probability_mass() -> None:
    # Given: a symmetric empirical distribution has variance exactly .0001.
    dates = kst_closes(pd.bdate_range("1998-01-02", periods=504))
    returns = pd.Series(np.tile([-0.01, 0.01], 252), index=dates)
    # When
    forecasts = forecast_target(ForecastRequest(returns, "QQQ", "USD"))
    # Then: N252 estimates population variance with ddof=1, but HS's distribution
    # moments must use its own equal probability masses, not that estimator correction.
    hs = forecasts.loc[(forecasts.model == "HS252") & (forecasts.horizon == 1)]
    assert hs["var"].to_numpy() == pytest.approx(np.full(len(hs), 0.0001))


def test_sparse_coverage_keeps_exact_binomial_evidence_and_boundary_interval() -> None:
    # Given: all five observations are exceptions, without quantile ties.
    result = coverage_diagnostics(np.full(5, -1.0), np.zeros(5), 0.05)
    # When / Then: asymptotic p is withheld, but exact tail probability is available.
    assert np.isnan(result.kupiec_p_value)
    assert result.binomial_exact_p_value == pytest.approx(0.05**5)
    assert result.strict_ci_high == 1.0
    assert result.strict_ci_low == pytest.approx(0.025 ** (1 / 5))
