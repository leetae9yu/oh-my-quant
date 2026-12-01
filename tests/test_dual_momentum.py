import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.dual_momentum import monthly_dual_momentum


def test_dual_momentum_uses_completed_us_close_before_kst_funding() -> None:
    # Given: the old QQQ loss and GLD gain are known; buy-day moves are not.
    closes = kst_closes(pd.bdate_range("2024-10-01", "2025-03-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["QQQ", "GLD"])
    prior = int(closes.get_indexer(kst_closes(pd.DatetimeIndex(["2025-01-20"])))[0])
    buy = int(closes.get_indexer(kst_closes(pd.DatetimeIndex(["2025-02-03"])))[0])
    returns.iloc[prior, 0] = -0.1
    returns.iloc[prior, 1] = 0.1
    returns.iloc[buy, 0] = 0.8
    returns.iloc[buy, 1] = -0.8

    # When: both February and March contributions receive a causal signal.
    selected = monthly_dual_momentum(returns, "2025-02-01", "2025-03-01")

    # Then: the February decision sees only January; March sees the reversal.
    assert selected["2025-02"] == {"GLD": 0.9, "BIL": 0.1}
    assert selected["2025-03"] == {"QQQ": 0.9, "BIL": 0.1}


def test_dual_momentum_requires_both_opposite_trends() -> None:
    closes = kst_closes(pd.bdate_range("2024-10-01", "2025-03-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["QQQ", "GLD"])
    prior = int(closes.get_indexer(kst_closes(pd.DatetimeIndex(["2025-01-20"])))[0])
    returns.iloc[prior, 0] = -0.1

    assert monthly_dual_momentum(returns, "2025-02-01", "2025-02-01") == {
        "2025-02": {"QQQ": 0.9, "BIL": 0.1}
    }
