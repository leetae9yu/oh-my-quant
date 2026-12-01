from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_allocation import AllocationModel, prepare_allocation_signals
from omq.research.adaptive_allocation_geometry import (
    erc_weights, hierarchical_weights, hierarchy_order, sector_regression, sector_scores,
)
from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_types import ASSETS, GLOBAL, SECTORS, AdaptiveMarketBundle, Array


def synthetic_bundle(n: int = 810) -> AdaptiveMarketBundle:
    dates = pd.bdate_range("1998-01-01", periods=n, tz="Asia/Seoul") + pd.Timedelta(hours=6)
    rng = np.random.default_rng(20261003)
    returns = rng.normal(.0003, .008, (n, len(ASSETS)))
    returns[:, ASSETS.index("BIL")] = rng.normal(.00005, .00005, n)
    market = PortfolioMarket(
        dates, ASSETS, np.ones_like(returns), np.zeros_like(returns), {},
        dates.to_numpy(dtype="datetime64[ns]").astype(np.int64), np.ones(n), np.ones(n),
    )
    return AdaptiveMarketBundle(
        market, np.ones_like(returns), returns, returns.copy(),
        np.ones_like(returns, dtype=np.bool_), np.zeros_like(returns, dtype=np.bool_), (), (),
    )


@pytest.mark.parametrize("model,maturity", [
    ("P07", 262), ("P08", 251), ("P09", 262), ("P10", 251), ("P11", 503),
    ("P13", 377), ("P15", 629), ("P16", 377), ("P19", 629), ("P20", 755),
])
def test_exact_api_pair_and_sparse_readiness(model: AllocationModel, maturity: int) -> None:
    # Given
    bundle = synthetic_bundle(maturity + 2)
    positions = np.array([maturity - 1, maturity], dtype=np.int64)
    # When
    pair = prepare_allocation_signals(bundle, feature_panel(bundle), model, positions=positions)
    # Then
    assert [signal.name for signal in pair] == [model, f"C_{model}"]
    for signal in pair:
        assert signal.weights.shape == (maturity + 2, 24)
        np.testing.assert_array_equal(np.flatnonzero(signal.computed), positions)
        np.testing.assert_array_equal(np.flatnonzero(signal.ready), [maturity])
        assert np.isnan(signal.weights[~signal.ready]).all()
        assert np.isfinite(signal.weights[signal.ready]).all()
        assert signal.weights[maturity].min() >= 0
        assert signal.weights[maturity].sum() == pytest.approx(1, abs=1e-8)
        assert signal.weights[maturity, ASSETS.index("QLD")] <= .5 + 1e-8


def test_residual_momentum_retains_alpha_and_reversal_removes_it() -> None:
    # Given: known constant alpha and a negatively loaded sector.
    market = .002 + .01 * np.sin(np.arange(252))
    sectors = np.column_stack((.003 + 2 * market, -.003 - market))
    alpha, beta = sector_regression(market, sectors)
    # When
    momentum, _, reversal = sector_scores(market, sectors, alpha, beta)
    # Then: centered ridge fit has analytic slopes, unpenalized intercepts.
    np.testing.assert_allclose(beta, np.array([2., -1.]) / 1.01)
    np.testing.assert_allclose(alpha, sectors.mean(axis=0) - beta * market.mean())
    assert momentum[0] > 0 > momentum[1]
    residual = sectors - alpha - market[:, None] * beta
    np.testing.assert_allclose(residual.mean(axis=0), 0, atol=1e-16)
    expected = -residual[-5:].sum(axis=0) / (np.sqrt(5) * np.maximum(residual[-63:].std(axis=0), .0001))
    np.testing.assert_allclose(reversal, expected)
    assert np.sign(reversal[0]) == -np.sign(residual[-5:, 0].sum())


def test_sector_fit_waits_for_monthly_timestamp_and_ignores_activation_return() -> None:
    bundle = synthetic_bundle(400)
    fit = pd.Timestamp("1999-01-01 09:00", tz="Asia/Seoul")
    activation = int(bundle.native.closes.searchsorted(fit, side="right"))
    positions = np.array([activation - 1, activation], dtype=np.int64)
    original, _ = prepare_allocation_signals(bundle, feature_panel(bundle), "P07", positions=positions)
    assert original.fit_audits[0].fit_at_kst == fit
    assert original.fit_audits[0].latest_label_kst < fit
    assert not original.ready[activation - 1] and original.ready[activation]
    changed = replace(bundle, learning_usd=bundle.learning_usd.copy())
    changed.learning_usd[activation] += .1
    perturbed, _ = prepare_allocation_signals(changed, feature_panel(changed), "P07", positions=positions)
    np.testing.assert_array_equal(
        original.forecasts["beta"][activation], perturbed.forecasts["beta"][activation],
    )


def test_sector_alphabetical_ties_and_adopted_reversal_control() -> None:
    # Given
    bundle = synthetic_bundle(270)
    sectors = [ASSETS.index(s) for s in SECTORS]
    bundle.learning_usd[:, sectors] = .001
    bundle.learning_krw[:, sectors] = .001
    features = feature_panel(bundle)
    # When
    momentum, _ = prepare_allocation_signals(bundle, features, "P07", positions=np.array([262]))
    _, reversal_control = prepare_allocation_signals(bundle, features, "P09", positions=np.array([262]))
    # Then
    assert [ASSETS[j] for j in np.flatnonzero(momentum.weights[262, :-1] > .21)] == ["XLB", "XLE", "XLF"]
    np.testing.assert_allclose(reversal_control.weights[262, sectors], .8 / 9)
    assert reversal_control.weights[262, ASSETS.index("BIL")] == .2


def test_hierarchy_ties_are_permutation_invariant_and_erc_equalizes_risk() -> None:
    # Given
    names = ("D", "B", "A", "C")
    covariance = np.eye(4)
    # When
    order = hierarchy_order(covariance, names)
    hierarchical = hierarchical_weights(np.diag([1., 4., 9., 16.]), names)
    erc = erc_weights(np.diag([1., 4., 9., 16.]))
    # Then
    assert tuple(names[j] for j in order) == ("A", "B", "C", "D")
    np.testing.assert_allclose(hierarchical, (1 / np.array([1., 4., 9., 16.])) / np.sum(1 / np.array([1., 4., 9., 16.])))
    contributions = erc * (np.diag([1., 4., 9., 16.]) @ erc)
    np.testing.assert_allclose(contributions, contributions.mean(), atol=1e-7)


def test_multiscale_trend_does_not_reexpand_and_uses_available_assets() -> None:
    # Given: only three mature A assets, all falling; no future-universe delay.
    bundle = synthetic_bundle(253)
    bundle.learning_usd[:] = np.nan
    bundle.learning_krw[:] = np.nan
    for name in ("SPY", "QQQ", "GLD", "BIL"):
        bundle.learning_usd[:, ASSETS.index(name)] = -.001
        bundle.learning_krw[:, ASSETS.index(name)] = -.001
    # When
    signal, control = prepare_allocation_signals(bundle, feature_panel(bundle), "P08", positions=np.array([251]))
    # Then
    assert signal.ready[251]
    assert signal.weights[251, ASSETS.index("BIL")] == 1
    assert control.weights[251, ASSETS.index("BIL")] == .5
    assert signal.weights[251, ASSETS.index("IEF")] == 0


def test_interior_missing_history_is_failure_not_readiness() -> None:
    # Given
    bundle = synthetic_bundle(260)
    bundle.learning_krw[200, ASSETS.index("QQQ")] = np.nan
    # When / Then
    with pytest.raises(AdaptiveNumericalError, match="interior missing"):
        prepare_allocation_signals(bundle, feature_panel(bundle), "P10", positions=np.array([259]))


def test_conditional_hedge_control_uses_only_current_mature_hedges() -> None:
    # Given
    bundle = synthetic_bundle(506)
    for name in ("IEF", "TLT"):
        bundle.learning_krw[:100, ASSETS.index(name)] = np.nan
    # When
    signal, control = prepare_allocation_signals(bundle, feature_panel(bundle), "P11", positions=np.array([503]))
    # Then
    assert signal.ready[503]
    assert signal.weights[503, ASSETS.index("QQQ")] == .6
    assert control.weights[503, ASSETS.index("GLD")] == .2
    assert control.weights[503, ASSETS.index("BIL")] == .2
    assert control.weights[503, ASSETS.index("IEF")] == 0


@pytest.mark.parametrize("model", ["P07", "P08", "P09", "P10", "P11", "P13", "P15", "P16", "P19", "P20"])
def test_future_market_changes_leave_past_pair_identical(model: AllocationModel) -> None:
    # Given
    bundle = synthetic_bundle(780)
    usd, krw = bundle.learning_usd.copy(), bundle.learning_krw.copy()
    usd[761:], krw[761:] = -.3, .2
    changed = replace(bundle, learning_usd=usd, learning_krw=krw)
    positions = np.array([760], dtype=np.int64)
    # When
    original = prepare_allocation_signals(bundle, feature_panel(bundle), model, positions=positions)
    perturbed = prepare_allocation_signals(changed, feature_panel(changed), model, positions=positions)
    # Then
    for first, second in zip(original, perturbed, strict=True):
        np.testing.assert_array_equal(first.weights, second.weights)
        for key in first.forecasts:
            np.testing.assert_array_equal(first.forecasts[key][760], second.forecasts[key][760])


def test_late_global_listing_does_not_postpone_existing_models() -> None:
    # Given
    bundle = synthetic_bundle(400)
    late = [ASSETS.index(s) for s in GLOBAL if s not in ("SPY", "QQQ", "GLD")]
    bundle.learning_krw[:300, late] = np.nan
    # When
    signal, control = prepare_allocation_signals(bundle, feature_panel(bundle), "P16", positions=np.array([377]))
    # Then
    assert signal.ready[377] and control.ready[377]
    np.testing.assert_array_equal(signal.weights[377, late], 0)


def test_declared_core_ipo_proxy_does_not_break_learning_readiness() -> None:
    # Given: learning has a declared observation while actual first-return is undefined.
    bundle = synthetic_bundle(270)
    gld = ASSETS.index("GLD")
    bundle.actual_mask[:260, gld] = False
    bundle.proxy_learning[:261, gld] = True
    bundle.learning_krw[260, gld] = .001
    # When
    signal, _ = prepare_allocation_signals(
        bundle, feature_panel(bundle), "P10", positions=np.array([259, 260, 261]),
    )
    # Then
    assert signal.ready[[259, 260, 261]].all()
    assert np.isfinite(signal.weights[[259, 260, 261], gld]).all()
