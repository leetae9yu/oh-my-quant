import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.risk_switch import monthly_regime_weights


def test_buy_day_crash_affects_only_the_next_month_signal() -> None:
    # Given: positive prior momentum, then a 60% crash on February's buy day.
    closes = kst_closes(pd.bdate_range("2024-10-01", "2025-03-10"))
    spy_returns = pd.Series(0.0, index=closes)
    prior_gain = kst_closes(pd.DatetimeIndex(["2025-01-20"]))[0]
    crash = kst_closes(pd.DatetimeIndex(["2025-02-03"]))[0]
    spy_returns.iloc[closes.get_indexer(pd.DatetimeIndex([prior_gain]))[0]] = 0.1
    spy_returns.iloc[closes.get_indexer(pd.DatetimeIndex([crash]))[0]] = -0.6

    # When: February and March allocations use only completed US closes.
    schedule = monthly_regime_weights(spy_returns, "2025-02-01", "2025-03-01")

    # Then: the crash cannot change February's order; March is defensive.
    assert schedule["2025-02"]["QQQ"] == 0.4
    assert schedule["2025-03"]["BIL"] == 0.4
