import numpy as np
import pandas as pd
import pytest

from omq.research.adaptive_hedge_diagnostics import hedge_covariance_rows
from omq.research.adaptive_types import ASSETS, PreparedSignals


def test_hedge_covariance_summary_never_zero_fills_held_missing_assets() -> None:
    # Given: the held GLD covariance is absent at the second origin.
    covariance = np.full((2, 5, 5), np.nan)
    covariance[:, 0, 1] = [-.02, np.nan]
    covariance[:, 0, 2] = [.01, .02]
    weights = np.zeros((2, len(ASSETS) + 1))
    weights[:, ASSETS.index("QQQ")] = .6
    weights[:, ASSETS.index("GLD")] = .1
    weights[:, ASSETS.index("IEF")] = .3
    ready = np.ones(2, dtype=np.bool_)
    signal = PreparedSignals("P11", weights, ready, ready, {
        "unconditional_covariance": covariance,
        "tail_covariance": 3 * covariance,
    })
    # When
    rows = hedge_covariance_rows(signal, [(0, weights[0]), (1, weights[1])])
    result = pd.DataFrame(rows).set_index(["conditioning", "hedge"])
    # Then: individual IEF remains observed, but the incomplete basket is unavailable.
    assert result.loc[("unconditional", "GLD"), "observations"] == 1
    assert result.loc[("unconditional", "IEF"), "mean_covariance"] == pytest.approx(.015)
    basket = ("unconditional", "normalized_hedge_basket")
    assert result.loc[basket, "observations"] == 1
    assert result.loc[basket, "unavailable_diagnostics"] == 1
    assert result.loc[basket, "mean_covariance"] == pytest.approx(.0025)
    assert result.loc[("QQQ_worst10pct", "normalized_hedge_basket"), "mean_covariance"] == pytest.approx(.0075)
