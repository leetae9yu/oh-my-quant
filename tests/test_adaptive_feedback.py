from dataclasses import replace

import numpy as np
import pytest

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_feedback import expert_step, prepare_expert_signals, prepare_quantile_feedback
from omq.research.adaptive_types import PreparedSignals
from tests.test_adaptive_allocation import synthetic_bundle


def test_virtual_entry_does_not_earn_execution_close_return() -> None:
    cash = np.zeros((4, 24))
    cash[:, -1] = 1
    stock = np.zeros_like(cash)
    stock[:, 0] = 1
    earned, held = expert_step(cash, stock, np.full(23, .50))
    np.testing.assert_allclose(earned, -.001)
    next_earned, _ = expert_step(held, stock, np.full(23, .10))
    np.testing.assert_allclose(next_earned, .10)
    flipped = stock.copy()
    flipped[:, 0], flipped[:, 1] = 0, 1
    switched, _ = expert_step(held, flipped, np.zeros(23))
    np.testing.assert_allclose(switched, -.002)


def test_expert_mixture_is_bounded_and_never_uses_future_returns() -> None:
    bundle = synthetic_bundle(155)
    experts: list[PreparedSignals] = []
    for name, asset in zip(("P01", "P08", "P13", "P19"), range(4), strict=True):
        target = np.zeros((155, 24))
        target[:, asset] = 1
        experts.append(PreparedSignals(name, target, np.ones(155, bool), np.ones(155, bool), {}))
    original, control = prepare_expert_signals(bundle, tuple(experts))
    assert not original.ready[125] and original.ready[126]
    assert (original.forecasts["expert_weights"][126:] >= .02).all()
    np.testing.assert_allclose(control.weights[126:, :4], .25)
    perturbed = replace(bundle, learning_usd=bundle.learning_usd.copy())
    perturbed.learning_usd[140:] = .4
    changed, _ = prepare_expert_signals(perturbed, tuple(experts))
    np.testing.assert_array_equal(changed.weights[:140], original.weights[:140])


def test_quantile_feedback_uses_only_mature_errors_and_exact_order_statistic() -> None:
    bundle = synthetic_bundle(120)
    targets = np.zeros((120, 24))
    targets[:, 1] = 1
    quantiles = np.full((120, 23, 5), -.1)
    base = PreparedSignals("P02", targets, np.ones(120, bool), np.ones(120, bool), {"quantiles": quantiles})
    labels = np.zeros((120, 23))
    labels[:63, 1] = -.3
    features = FeaturePanel(np.zeros((120, 23, 13)), labels, labels, labels, np.arange(120) + 22)
    treatment, control = prepare_quantile_feedback(bundle, features, base)
    assert not treatment.ready[83] and treatment.ready[84]
    assert treatment.forecasts["calibration_count"][84, 1] == 63
    assert treatment.forecasts["lower_bound"][84, 1] == pytest.approx(-.3)
    assert treatment.weights[84, 1] == pytest.approx(.02 / .3)
    assert control.weights[84, 1] == 1
    changed = replace(features, forward_return=labels.copy())
    changed.forward_return[63:] = -.9
    perturbed, _ = prepare_quantile_feedback(bundle, changed, base)
    np.testing.assert_array_equal(perturbed.weights[:85], treatment.weights[:85])
