import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.sector_rotation import sector_relative_weights


def test_sector_rotation_uses_last_completed_close_before_kst_funding() -> None:
    # Given: health led until January; February's buy-day reversal is unavailable.
    closes = kst_closes(pd.bdate_range("2023-01-02", "2025-03-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["XLK", "XLV"])
    jan = kst_closes(pd.DatetimeIndex(["2025-01-20"]))[0]
    buy = kst_closes(pd.DatetimeIndex(["2025-02-03"]))[0]
    returns.loc[jan, "XLV"] = 0.1
    returns.loc[buy, "XLK"] = 1.0

    # When: both February and March funding decisions use their own past closes.
    result = sector_relative_weights(returns, "2025-02-01", "2025-03-01")

    # Then: the Feb buy-day tech surge changes March, not February.
    assert result == {"2025-02": {"XLV": 1.0}, "2025-03": {"XLK": 1.0}}


def test_sector_rotation_has_explicit_pre_history_cold_start() -> None:
    # Given: fewer than 252 observed trading returns at the 2000 January funding.
    closes = kst_closes(pd.bdate_range("1999-04-01", "2000-01-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["XLK", "XLV"])
    returns.loc[closes[50], "XLK"] = 1.0

    # When: the rule is used at the beginning of the early cohort.
    result = sector_relative_weights(returns, "2000-01-01", "2000-01-01")

    # Then: XLV is chosen without inventing an unobserved 1998-99 trend.
    assert result == {"2000-01": {"XLV": 1.0}}
