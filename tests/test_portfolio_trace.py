from dataclasses import replace

import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioPlan, make_market, run_portfolio_dca


def test_recorded_exposure_drifts_without_changing_accounting() -> None:
    # Given: the first sleeve doubles after the single equal-weight purchase.
    closes = kst_closes(pd.bdate_range("2025-01-27", "2025-03-05"))
    returns = pd.DataFrame(0.0, index=closes, columns=["QQQ", "BIL"])
    jump = kst_closes(pd.DatetimeIndex(["2025-02-10"]))[0]
    returns.loc[jump, "QQQ"] = 1.0
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    plan = PortfolioPlan({"QQQ": 0.5, "BIL": 0.5}, "2025-02-01", "2025-02-01")
    plain = run_portfolio_dca(market, plan)
    # When
    traced = run_portfolio_dca(market, replace(plan, record_weights=True))
    # Then: trace measures actual shares, not the unchanged 50% target.
    assert traced.daily_weights is not None
    assert traced.daily_weights.loc[jump, "QQQ"] == pytest.approx(2 / 3)
    assert traced.daily_weights.loc[jump, "BIL"] == pytest.approx(1 / 3)
    assert traced.terminal_krw == plain.terminal_krw
    assert traced.xirr == plain.xirr
    assert traced.average_nav_krw == plain.average_nav_krw
    pd.testing.assert_series_equal(traced.daily_twr_krw, plain.daily_twr_krw)
    assert plain.daily_weights is None
