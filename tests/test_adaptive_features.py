from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, Array


def bundle(usd: Array, krw: Array) -> AdaptiveMarketBundle:
    dates = pd.bdate_range("1998-01-01", periods=len(usd), tz="Asia/Seoul")
    market = PortfolioMarket(
        dates, ASSETS, np.ones_like(usd), np.zeros_like(usd), {},
        dates.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        np.ones(len(dates)), np.ones(len(dates)),
    )
    return AdaptiveMarketBundle(
        market, np.ones_like(usd), usd, krw,
        np.ones_like(usd, dtype=np.bool_), np.zeros_like(usd, dtype=np.bool_), (), (),
    )


def test_features_use_known_returns_and_separate_learning_fx() -> None:
    # Given
    usd = np.full((320, len(ASSETS)), 0.01)
    inputs = bundle(usd, (1 + usd) * 1.001 - 1)
    # When
    result = feature_panel(inputs)
    # Then
    assert result.values[270, 0, 0] == pytest.approx(5 * np.log1p(0.01))
    assert result.values[270, 0, 11] == pytest.approx(21 * np.log1p(0.001))
    assert result.values[270, 0, 8] == pytest.approx(0)
    assert np.isnan(result.values[:251]).all()


def test_label_excludes_entry_return_and_includes_last_holding_return() -> None:
    # Given
    returns = np.zeros((320, len(ASSETS)))
    returns[271] = 0.5
    returns[272] = -0.2
    returns[273] = 0.25
    returns[292] = 0.1
    returns[293] = 0.8
    # When
    result = feature_panel(bundle(returns, returns))
    # Then: the .5 entry return and .8 after-exit return are not owned.
    assert result.forward_return[270, 0] == pytest.approx(0.1)
    assert result.forward_drawdown[270, 0] == pytest.approx(0.2)
    assert result.forward_downside[270, 0] == pytest.approx(0.04 / 21)
    assert result.label_end_position[270] == 292
    assert np.isnan(result.forward_return[-22:]).all()


def test_future_changes_do_not_rewrite_features_or_make_unlisted_history() -> None:
    # Given
    usd = np.zeros((350, len(ASSETS)))
    usd[:120, -1] = np.nan
    inputs = bundle(usd, usd.copy())
    changed = usd.copy()
    changed[301:] = 0.2
    # When
    original = feature_panel(inputs)
    perturbed = feature_panel(replace(inputs, learning_usd=changed, learning_krw=changed))
    # Then
    np.testing.assert_array_equal(original.values[:301], perturbed.values[:301])
    assert np.isnan(original.values[:, -1]).all()
