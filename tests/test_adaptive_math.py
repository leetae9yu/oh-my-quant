import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from omq.research import adaptive_math

from omq.research.adaptive_math import feasibility_guard, fractional_es_loss, mean_variance_target
from omq.research.adaptive_types import ASSETS


def test_feasible_cash_optimum_has_an_independent_certificate_despite_status_eight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # All risky means are negative; PSD risk and the tiny tie term make cash optimal.
    # Keep the exact solver output and status, not a mock which pretends success.
    def terminated(*args: object, **kwargs: object) -> OptimizeResult:
        return OptimizeResult(x=np.array([0., 1.]), success=False, status=8, message="Positive directional derivative")

    monkeypatch.setattr(adaptive_math, "minimize", terminated)
    with pytest.warns(RuntimeWarning, match="first-order certificate"):
        target = mean_variance_target((ASSETS.index("QQQ"),), np.array([-.001]), np.array([[.01]]))
    assert target[-1] == 1


def test_failed_nonoptimal_solver_output_remains_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def terminated(*args: object, **kwargs: object) -> OptimizeResult:
        return OptimizeResult(x=np.array([1., 0.]), success=False, status=8, message="nonoptimal")

    monkeypatch.setattr(adaptive_math, "minimize", terminated)
    with pytest.raises(adaptive_math.AdaptiveNumericalError, match="nonoptimal"):
        _ = mean_variance_target((ASSETS.index("QQQ"),), np.array([-.001]), np.array([[.01]]))


def test_common_guard_preserves_capital_but_reduces_excess_equity_leverage() -> None:
    # Given
    weights = np.zeros(len(ASSETS) + 1)
    weights[ASSETS.index("QLD")] = 0.8
    weights[ASSETS.index("QQQ")] = 0.2
    # When
    guarded = feasibility_guard(weights)
    # Then
    assert guarded[ASSETS.index("QLD")] == pytest.approx(0.5)
    assert guarded[ASSETS.index("QQQ")] == pytest.approx(0.5)
    assert guarded.sum() == pytest.approx(1)
    assert weights[ASSETS.index("QLD")] == 0.8


def test_quadratic_utility_matches_the_single_asset_closed_form() -> None:
    # Given: maximize .04*w - 2*.04*w^2, ignoring only the declared tiny tie term.
    # When
    target = mean_variance_target((ASSETS.index("QQQ"),), np.array([0.04]), np.array([[0.04]]))
    # Then: the exact derivative includes cash's tie regularizer too.
    optimum = (0.04 + 2e-8) / (0.16 + 4e-8)
    assert target[ASSETS.index("QQQ")] == pytest.approx(optimum, abs=1e-6)
    assert target[-1] == pytest.approx(1 - optimum, abs=1e-6)


def test_fractional_tail_boundary_differs_from_ceil_sample_average() -> None:
    # Given: the worst2.5 of ten observations are -10%,-6%,andhalf of-2%.
    returns = np.array([-0.1, -0.06, -0.02, 0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    # When
    result = fractional_es_loss(returns, probability=0.25)
    # Then
    assert result == pytest.approx(0.068)
