import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.nasdaq_concentration import monthly_concentration


def test_annual_cap_acceleration_uses_only_previous_month_before_funding() -> None:
    # Given: exactly 20% more cap concentration than twelve months earlier.
    closes = kst_closes(pd.bdate_range("1999-03-01", "2000-05-10"))
    qqq = pd.Series(0.0, index=closes)
    shares = pd.DataFrame([
        {"session": pd.Timestamp("1998-12-31"), "selected": 500,
         "unique_shares": 500, "share": 0.50},
        {"session": pd.Timestamp("1999-12-31"), "selected": 500,
         "unique_shares": 500, "share": 0.60},
    ])
    baseline = monthly_concentration(qqq, shares, "2000-01-01", "2000-01-01")
    changed_qqq = qqq.copy()
    buy = kst_closes(pd.DatetimeIndex(["2000-01-03"]))[0]
    changed_qqq.loc[buy:buy] = -0.20

    # When: the first unobserved purchase-day closing return becomes a crash.
    changed = monthly_concentration(
        changed_qqq, shares, "2000-01-01", "2000-01-01"
    )

    # Then: the warning stays frozen, while its future loss label changes.
    assert changed["2000-01"].warning is True
    assert baseline["2000-01"].warning is True
    assert changed["2000-01"].loss_event is True
    assert baseline["2000-01"].loss_event is False


def test_annual_cap_acceleration_rejects_incomplete_asof_universe() -> None:
    # Given: a missing eligible ordinary share in the twelve-month comparison.
    closes = kst_closes(pd.bdate_range("1999-03-01", "2000-05-10"))
    qqq = pd.Series(0.0, index=closes)
    shares = pd.DataFrame([
        {"session": pd.Timestamp("1998-12-31"), "selected": 499,
         "unique_shares": 499, "share": 0.50},
        {"session": pd.Timestamp("1999-12-31"), "selected": 500,
         "unique_shares": 500, "share": 0.60},
    ])

    # When: January funding reads the historical cap cohort.
    with pytest.raises(ValueError, match="cohort incomplete"):
        monthly_concentration(qqq, shares, "2000-01-01", "2000-01-01")
