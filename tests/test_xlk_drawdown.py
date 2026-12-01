import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.xlk_drawdown import (
    AGGRESSIVE, DEFENSIVE, monthly_xlk_drawdown_weights,
)


def test_previous_but_not_current_us_close_can_trigger_defense() -> None:
    days = pd.bdate_range("1999-04-01", "2000-06-30")
    closes = kst_closes(days)
    returns = pd.Series(0.0, index=closes)
    funding = pd.Timestamp("2000-01-03 09:00", tz="Asia/Seoul")
    buy = int(closes.searchsorted(funding, side="right"))
    returns.iloc[buy - 2] = -0.25
    prior = monthly_xlk_drawdown_weights(returns, "2000-01-01", "2000-02-01")
    assert prior["2000-01"] == DEFENSIVE

    changed = returns.copy()
    changed.iloc[buy - 1] = 2.0
    after = monthly_xlk_drawdown_weights(changed, "2000-01-01", "2000-02-01")
    assert after["2000-01"] == prior["2000-01"]


def test_126_session_peak_window_excludes_older_spike() -> None:
    days = pd.bdate_range("1999-04-01", "2000-06-30")
    closes = kst_closes(days)
    returns = pd.Series(0.0, index=closes)
    funding = pd.Timestamp("2000-01-03 09:00", tz="Asia/Seoul")
    buy = int(closes.searchsorted(funding, side="right"))
    returns.iloc[buy - 127] = 0.50
    assert monthly_xlk_drawdown_weights(
        returns, "2000-01-01", "2000-01-01"
    )["2000-01"] == AGGRESSIVE
