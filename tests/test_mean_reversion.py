import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.mean_reversion import monthly_mean_reversion_weights


def test_buy_day_loss_changes_only_the_next_month_loser_ranking() -> None:
    # Given: QQQ and GLD lag before February funding; SPY crashes after it.
    closes = kst_closes(pd.bdate_range("2024-10-01", "2025-03-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"])
    gain_day = closes.get_indexer(kst_closes(pd.DatetimeIndex(["2025-01-20"])))[0]
    crash_day = closes.get_indexer(kst_closes(pd.DatetimeIndex(["2025-02-03"])))[0]
    returns.iloc[gain_day] = [0.05, -0.2, 0.02, -0.1, -0.9]
    returns.iloc[crash_day, 0] = -0.5

    # When: rankings are formed before February and March KST funding.
    schedule = monthly_mean_reversion_weights(
        returns, "2025-02-01", "2025-03-01"
    )

    # Then: February cannot see the SPY crash; BIL stays at 20% despite its loss.
    assert schedule["2025-02"] == {"QQQ": 0.4, "GLD": 0.4, "BIL": 0.2}
    assert schedule["2025-03"] == {"SPY": 0.4, "QQQ": 0.4, "BIL": 0.2}
