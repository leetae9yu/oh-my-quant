import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.cpu_models import ModelKind, monthly_model_weights
from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel


@pytest.mark.parametrize("kind", ["extra_trees", "knn"])
def test_model_does_not_train_on_current_month_buy_close(kind: ModelKind) -> None:
    # Given: all training returns are flat until a future SPY buy close jumps.
    days = pd.bdate_range("1999-12-01", "2006-12-29")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    krw = usd.copy()
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    original = monthly_model_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01", kind
    )
    first_model = original.first_model_month
    funding = (
        (pd.Timestamp(first_model + "-01") + pd.offsets.BDay(0))
        .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    )
    krw.iloc[int(closes.searchsorted(funding, side="right")), 0] = 0.8

    # When: data from the buy close after KST funding is present in the panel.
    changed = monthly_model_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01", kind
    )

    # Then: neither model nor the 61-month cold start could have seen it.
    assert first_model == "2005-05"
    assert changed.predictions[first_model] == original.predictions[first_model]
    assert changed.schedule["2000-04"] == monthly_regime_weights(
        usd["SPY"], "2000-04-01", "2000-04-01"
    )["2000-04"]


@pytest.mark.parametrize("kind", ["extra_trees", "knn"])
def test_model_buys_the_two_best_forecast_assets(kind: ModelKind) -> None:
    # Given: completed TLT and GLD monthly gains consistently lead equities.
    days = pd.bdate_range("1999-12-01", "2006-12-29")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    krw = usd.copy()
    for month in pd.date_range("2000-04-01", "2006-11-01", freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        krw.iloc[int(closes.searchsorted(funding, side="right")), 2:4] = [0.03, 0.01]
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})

    # When: the first 60 completed monthly labels enable model predictions.
    result = monthly_model_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01", kind
    )

    # Then: leaders, not a fitted score printed without execution, receive new cash.
    assert result.schedule[result.first_model_month] == {
        "TLT": 0.4, "GLD": 0.4, "BIL": 0.2
    }
