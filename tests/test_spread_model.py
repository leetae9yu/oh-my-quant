import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.spread_model import monthly_spread_weights
from omq.strategies.training_data import RidgePanel


def test_boosted_spread_rotates_only_after_twelve_month_label_matures() -> None:
    # Given: long-run GLD gains exceed QQQ while an extra QQQ jump comes after funding.
    days = pd.bdate_range("1999-12-01", "2008-12-31")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    krw = usd.copy()
    for month in pd.date_range("2000-04-01", "2008-11-01", freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        krw.iloc[int(closes.searchsorted(funding, side="right")), 3] = 0.02
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    original = monthly_spread_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2008-12-01"
    )
    first = original.first_model_month
    funding = (
        (pd.Timestamp(first + "-01") + pd.offsets.BDay(0))
        .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    )
    krw.iloc[int(closes.searchsorted(funding, side="right")), 1] = 0.8

    # When: the panel includes a QQQ price not available when this order was set.
    changed = monthly_spread_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2008-12-01"
    )

    # Then: the funded order cannot react and GLD's mature spread wins.
    assert original.predictions[first] == changed.predictions[first]
    assert original.schedule[first] == {"GLD": 0.9, "BIL": 0.1}
    assert changed.schedule[first] == original.schedule[first]
