import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.curve_forecast import forecast_20y_change
from omq.strategies.training_data import RidgePanel


def test_curve_forecast_cannot_read_buy_day_treasury_jump() -> None:
    days = pd.bdate_range("1999-09-01", "2007-12-31")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    panel = RidgePanel(usd, usd, pd.Series(1000.0, index=closes), rates)
    first = forecast_20y_change(panel, "2000-01-01", "2007-12-01")
    fit = next(iter(first.predictions))
    funding = (
        (pd.Timestamp(fit + "-01") + pd.offsets.BDay(0))
        .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    )
    buy = int(closes.searchsorted(funding, side="right"))
    changed = rates.copy()
    changed.loc[buy, "20 Yr"] = 8.0
    altered = forecast_20y_change(
        RidgePanel(usd, usd, panel.fx, changed), "2000-01-01", "2007-12-01"
    )
    assert first.trained_months[fit] == altered.trained_months[fit] == 60
    assert first.predictions[fit] == altered.predictions[fit]
