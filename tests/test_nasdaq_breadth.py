import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.nasdaq_breadth import monthly_nasdaq_breadth


def test_breadth_warning_uses_previous_month_close_not_future_buy_day() -> None:
    # Given: December's 320/500 decliners and a later January purchase-day loss.
    closes = kst_closes(pd.bdate_range("1999-03-01", "2000-04-30"))
    qqq = pd.Series(0.0, index=closes)
    rows = pd.DataFrame([{
        "session": pd.Timestamp("1999-12-31"), "selected": 500,
        "unique_shares": 500, "complete": 500, "decliners": 320,
    }])
    baseline = monthly_nasdaq_breadth(qqq, rows, "2000-01-01", "2000-01-01")
    changed_qqq = qqq.copy()
    buy = kst_closes(pd.DatetimeIndex(["2000-01-03"]))[0]
    changed_qqq.loc[buy:buy] = -0.2

    # When: a shock is observed after the KST January funding decision.
    changed = monthly_nasdaq_breadth(
        changed_qqq, rows, "2000-01-01", "2000-01-01"
    )

    # Then: warnings are invariant, but the future loss label changes.
    assert changed["2000-01"].weak_majority == baseline["2000-01"].weak_majority
    assert changed["2000-01"].narrow_leadership == baseline["2000-01"].narrow_leadership
    assert changed["2000-01"].loss_event is True
    assert baseline["2000-01"].loss_event is False


def test_breadth_refuses_month_with_insufficient_common_share_history() -> None:
    # Given: fewer than 475 stocks with 21 complete prior trading returns.
    closes = kst_closes(pd.bdate_range("1999-03-01", "2000-04-30"))
    qqq = pd.Series(0.0, index=closes)
    rows = pd.DataFrame([{
        "session": pd.Timestamp("1999-12-31"), "selected": 500,
        "unique_shares": 500, "complete": 474, "decliners": 320,
    }])

    # When: the January funding rule tries to read this incomplete market.
    with pytest.raises(ValueError, match="coverage below 475"):
        monthly_nasdaq_breadth(qqq, rows, "2000-01-01", "2000-01-01")
