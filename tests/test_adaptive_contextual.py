import numpy as np

from omq.research.adaptive_contextual import prepare_context
from omq.research.adaptive_types import ASSETS, GLOBAL
from tests.test_adaptive_allocation import synthetic_bundle


def test_global_reference_never_waits_for_future_funds() -> None:
    bundle = synthetic_bundle(270)
    late = [ASSETS.index(name) for name in GLOBAL if name not in ("SPY", "QQQ", "GLD")]
    bundle.learning_krw[:260, late] = np.nan
    reference = prepare_context(bundle, "C_A")
    assert reference.ready[251]
    np.testing.assert_allclose(reference.weights[251, [ASSETS.index(name) for name in ("SPY", "QQQ", "GLD")]], 1 / 3)
    np.testing.assert_array_equal(reference.weights[251, late], 0)


def test_leveraged_reference_is_nominal_until_the_account_access_map() -> None:
    bundle = synthetic_bundle(270)
    bundle.actual_mask[:, ASSETS.index("QLD")] = False
    reference = prepare_context(bundle, "C_L")
    assert reference.ready[251]
    assert reference.weights[251, ASSETS.index("QLD")] == .25
    assert reference.weights[251, ASSETS.index("QQQ")] == .5
