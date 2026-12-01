import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.nasdaq_relative_strength import monthly_relative_strength


def test_relative_warning_excludes_future_purchase_day_return() -> None:
    # Given: a known prior month median and an unobserved future QQQ shock.
    closes = kst_closes(pd.bdate_range("1999-03-01", "2000-04-30"))
    qqq = pd.Series(0.0, index=closes)
    rows = pd.DataFrame([{
        "session": pd.Timestamp("1999-12-31"), "selected": 500,
        "unique_shares": 500, "complete": 500, "median_return": -0.11,
    }])
    baseline = monthly_relative_strength(qqq, rows, "2000-01-01", "2000-01-01")
    changed_qqq = qqq.copy()
    buy = kst_closes(pd.DatetimeIndex(["2000-01-03"]))[0]
    changed_qqq.loc[buy:buy] = -0.2

    # When: only the future purchase session changes.
    changed = monthly_relative_strength(changed_qqq, rows, "2000-01-01", "2000-01-01")

    # Then: the signal is unchanged while the future event changes.
    assert changed["2000-01"].warning is baseline["2000-01"].warning is True
    assert changed["2000-01"].loss_event is True
    assert baseline["2000-01"].loss_event is False


def test_relative_warning_refuses_insufficient_prior_history() -> None:
    # Given: the month-end top 500 contain fewer than 475 complete histories.
    qqq = pd.Series(0.0, index=kst_closes(pd.bdate_range("1999-03-01", "2000-04-30")))
    rows = pd.DataFrame([{
        "session": pd.Timestamp("1999-12-31"), "selected": 500,
        "unique_shares": 500, "complete": 474, "median_return": -0.11,
    }])

    # When: the January decision requires the incomplete source.
    with pytest.raises(ValueError, match="coverage below 475"):
        monthly_relative_strength(qqq, rows, "2000-01-01", "2000-01-01")
