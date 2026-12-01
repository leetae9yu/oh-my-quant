"""Synthetic predictor fixtures; no source-market fit or account replay."""

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle


def synthetic_bundle(length: int = 870) -> AdaptiveMarketBundle:
    rng = np.random.default_rng(772)
    returns = rng.standard_t(5, (length, len(ASSETS))) * 0.007 + 0.0002
    actual = np.zeros_like(returns, dtype=np.bool_)
    active = [ASSETS.index(name) for name in ("SPY", "QQQ", "GLD", "BIL")]
    actual[:, active] = True
    returns[:, [j for j in range(len(ASSETS)) if j not in active]] = np.nan
    # Future listing cannot prevent the mature core from being fitted.
    ief = ASSETS.index("IEF")
    if length > 600:
        returns[600:, ief] = rng.normal(0.0001, 0.004, length - 600)
        actual[600:, ief] = True
    dates = (pd.bdate_range("1995-01-02", periods=length) + pd.Timedelta(hours=16))
    closes = dates.tz_localize("America/New_York").tz_convert("Asia/Seoul")
    prices = np.where(actual, 100.0, np.nan)
    fx = 1 + 0.0001 * np.sin(np.arange(length) / 9)
    native = PortfolioMarket(
        closes, ASSETS, prices, np.zeros_like(returns), {},
        closes.to_numpy(dtype="datetime64[ns]").astype(np.int64), np.ones(length), np.ones(length),
    )
    return AdaptiveMarketBundle(
        native, np.ones_like(returns), returns, (1 + returns) * fx[:, None] - 1,
        actual, np.zeros_like(actual), (), (),
    )
