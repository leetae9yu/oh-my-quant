import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.training_data import RidgePanel, monthly_samples


def test_twelve_month_label_matures_after_next_years_buy_close() -> None:
    # Given: April 2000's one-year outcome ends at April 2001's US buy close.
    days = pd.bdate_range("1999-12-01", "2002-12-31")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})

    # When: 12-month forecasts are built from the daily data.
    samples = monthly_samples(
        RidgePanel(usd, usd.copy(), fx, rates),
        "2000-04-01", "2002-12-01", horizon_months=12,
    )

    # Then: the April 2001 funding cannot know its own US close; May can.
    assert 0 not in samples.available(12)
    assert 0 in samples.available(13)
