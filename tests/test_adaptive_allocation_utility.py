from typing import Literal

import numpy as np
import pytest
from scipy.optimize import minimize

from omq.research.adaptive_allocation import prepare_allocation_signals
from omq.research.adaptive_allocation_utility import (
    drawdown_lattice, growth_target, kl_worst_mean, path_drawdown, simplex_lattice,
)
from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_math import fractional_es_loss
from omq.research.adaptive_types import ASSETS
from tests.test_adaptive_allocation import synthetic_bundle


def test_kl_radius_zero_is_exact_empirical_utility() -> None:
    # Given
    utilities = np.array([-.2, -.03, .01, .02, .04, .06])
    # When
    mean, probability = kl_worst_mean(utilities, 0)
    # Then
    assert mean == utilities.mean()
    np.testing.assert_array_equal(probability, np.full(6, 1 / 6))


def test_positive_kl_dual_matches_independent_primal_distribution() -> None:
    # Given
    utilities = np.array([-.2, -.03, .01, .02, .04, .06])
    primal = minimize(
        lambda v: float(v @ utilities), np.full(6, 1 / 6),
        method="SLSQP", bounds=[(1e-10, 1)] * 6,
        constraints=(
            {"type": "eq", "fun": lambda v: v.sum() - 1},
            {"type": "ineq", "fun": lambda v: .05 - np.sum(v * np.log(6 * v))},
        ), options={"maxiter": 500, "ftol": 1e-12},
    )
    assert primal.success
    # When
    robust, probability = kl_worst_mean(utilities, .05)
    # Then
    assert robust == pytest.approx(primal.fun, abs=1e-8)
    assert np.sum(probability * np.log(6 * probability)) == pytest.approx(.05)
    assert robust < utilities.mean()


def test_growth_radius_zero_matches_independent_scalar_optimum() -> None:
    # Given: half +20%, half -10% has interior log-optimum above zero.
    scenarios = np.array([[.2], [-.1]] * 63)
    # When
    result = growth_target((ASSETS.index("QQQ"),), scenarios)
    # Then: unconstrained optimum 2.5 is capped at one by long-only simplex.
    assert result[ASSETS.index("QQQ")] == pytest.approx(1, abs=1e-7)
    assert result[-1] == pytest.approx(0, abs=1e-7)


def test_qld_requires_actual_630_days_and_control_never_uses_it() -> None:
    # Given: tempting QLD data is present but not actual for its first 20 rows.
    bundle = synthetic_bundle(651)
    qld = ASSETS.index("QLD")
    bundle.learning_krw[:, qld] = .02
    bundle.actual_mask[:20, qld] = False
    positions = np.array([648, 649])
    # When
    signal, control = prepare_allocation_signals(bundle, feature_panel(bundle), "P19", positions=positions)
    # Then
    np.testing.assert_allclose(signal.weights[648], control.weights[648])
    assert signal.weights[648, qld] == 0
    assert signal.weights[649, qld] == pytest.approx(.5, abs=1e-7)
    np.testing.assert_array_equal(control.weights[positions, qld], 0)
    assert np.isnan(signal.forecasts["scenario_mean"][648, qld])


def test_lattice_has_exact_frozen_cardinality_and_spacing() -> None:
    # Given / When
    grid = simplex_lattice(5)
    # Then
    assert grid.shape == (10626, 5)
    np.testing.assert_allclose(grid.sum(axis=1), 1)
    np.testing.assert_allclose(grid * 20, np.rint(grid * 20))
    assert len(np.unique(grid, axis=0)) == 10626


def test_path_risk_distinguishes_same_terminal_return_different_order() -> None:
    # Given: same gross product .8*1.25*.8, different path drawdowns .2 vs .36.
    first = np.array([.8, 1.25, .8])
    second = np.array([1.25, .8, .8])
    paths = np.cumprod(np.stack((first, second)), axis=1)[..., None]
    # When
    drawdowns = path_drawdown(paths)[:, 0]
    # Then
    assert paths[0, -1, 0] == pytest.approx(paths[1, -1, 0])
    np.testing.assert_allclose(drawdowns, [.2, .36])
    assert fractional_es_loss(np.array([paths[0, -1, 0] - 1])) == pytest.approx(.2)


def test_drawdown_lattice_rejects_recovered_crash_despite_positive_terminal_mean() -> None:
    # Given: QQQ recovers to +10%, but crosses a 50% drawdown in every block.
    indices = tuple(ASSETS.index(name) for name in ("QQQ", "GLD", "BIL"))
    block = np.zeros((21, 3))
    block[0, 0], block[1, 0] = -.5, 1.2
    history = np.tile(block, (36, 1))
    spy = np.tile(np.r_[-.1, 1 / .9 - 1, np.zeros(19)], 36)
    # When
    signal, control, risk, control_risk, budget = drawdown_lattice(indices, history, spy, np.eye(3))
    # Then: .9*.1 budget admits .15 QQQ but not .20 QQQ.
    assert signal[ASSETS.index("QQQ")] == pytest.approx(.15)
    assert control[ASSETS.index("QQQ")] == 1
    assert risk <= budget
    assert control_risk == pytest.approx(.5)
    assert budget == pytest.approx(.09)


def test_p20_excludes_immature_ief_and_marks_only_requested_origins() -> None:
    # Given
    bundle = synthetic_bundle(800)
    bundle.learning_krw[:100, ASSETS.index("IEF")] = np.nan
    origins = np.array([754, 755, 763], dtype=np.int64)
    # When
    signal, control = prepare_allocation_signals(bundle, feature_panel(bundle), "P20", positions=origins)
    # Then
    np.testing.assert_array_equal(np.flatnonzero(signal.computed), origins)
    np.testing.assert_array_equal(np.flatnonzero(signal.ready), [755, 763])
    assert np.isnan(signal.weights[756]).all()
    assert signal.weights[755, ASSETS.index("IEF")] == 0
    np.testing.assert_array_equal(signal.ready, control.ready)


@pytest.mark.parametrize("model,maturity", [("P19", 629), ("P20", 755)])
def test_named_subset_does_not_wait_for_immature_core_hedges(
    model: Literal["P19", "P20"], maturity: int,
) -> None:
    # Given: QQQ/SPY are mature but all named hedge assets are newly available.
    bundle = synthetic_bundle(maturity + 1)
    excluded = [ASSETS.index(name) for name in ("GLD", "BIL", "IEF", "QLD")]
    bundle.learning_krw[:100, excluded] = np.nan
    # When
    pair = prepare_allocation_signals(
        bundle, feature_panel(bundle), model, positions=np.array([maturity]),
    )
    # Then
    for signal in pair:
        assert signal.ready[maturity]
        np.testing.assert_array_equal(signal.weights[maturity, excluded], 0)
        assert signal.weights[maturity].sum() == pytest.approx(1)
