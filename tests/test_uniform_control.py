import numpy as np
import pandas as pd

from omq.research.conditional_moments import HistoryWindow, conditional_moments, unconditional_moments


def test_uniform_state_control_preserves_the_conditional_shrinkage_path() -> None:
    # Given: no state information, with known risky mean 1% and cash mean 0.2%.
    returns = pd.DataFrame({"QQQ": np.linspace(-0.02, 0.04, 120), "BIL": np.full(120, 0.002)})
    probabilities = pd.DataFrame(0.25, index=returns.index, columns=range(4))
    baseline = unconditional_moments(returns)
    # When: the identical conditional estimator receives uniform probabilities.
    uniform = conditional_moments(HistoryWindow(returns, probabilities), np.full(4, 0.25), baseline)
    # Then: this control captures the extra shrinkage layer rather than reverting to B0.
    np.testing.assert_allclose(baseline.mean, [0.002 + (2 / 3) * 0.008, 0.002])
    np.testing.assert_allclose(uniform.mixture.mean, [0.002 + (8 / 9) * 0.008, 0.002])
    np.testing.assert_allclose(uniform.effective_samples, [120] * 4)
