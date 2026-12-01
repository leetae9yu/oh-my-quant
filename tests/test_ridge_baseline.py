import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.ridge_baseline import RidgePanel, _ridge_predict, monthly_ridge_weights


def test_ridge_predictions_follow_training_direction_with_a_constant_feature() -> None:
    # Given: opposite linear outcomes and a feature with zero training variance.
    x = np.array([[-2, 5], [-1, 5], [1, 5], [2, 5]], dtype=float)
    y = np.column_stack((x[:, 0], -x[:, 0]))

    # When: Ridge predicts two outcomes for an unseen positive input.
    prediction = _ridge_predict(x, y, np.array([[3.0, 5.0]]), 0.1)

    # Then: slopes have opposite signs and the constant input stays well-defined.
    assert prediction[0, 0] == pytest.approx(3 * 4 / 4.1)
    assert prediction[0, 1] == pytest.approx(-3 * 4 / 4.1)
    assert np.isfinite(prediction).all()


def test_monthly_training_waits_until_next_buy_close_is_known() -> None:
    # Given: enough zero-return history to graduate from the 60-label fixed-weight period.
    days = pd.bdate_range("1999-12-01", "2006-12-29")
    closes = kst_closes(days)
    tickers = ["SPY", "QQQ", "TLT", "GLD", "BIL"]
    usd = pd.DataFrame(0.0, index=closes, columns=tickers)
    krw = usd.copy()
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    original = monthly_ridge_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01"
    )
    first_model = next(month for month, count in original.trained_months.items() if count == 60)
    next_month = f"{pd.Timestamp(first_model + '-01') + pd.offsets.MonthBegin(1):%Y-%m}"
    funding = (
        (pd.Timestamp(first_model + "-01") + pd.offsets.BDay(0))
        .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    )
    buy = int(closes.searchsorted(funding, side="right"))
    krw.iloc[buy, 0] = 0.8  # Current month's US buy closes after KST funding.

    # When: the yet-unobserved 80% SPY return is inserted into the full data panel.
    changed = monthly_ridge_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01"
    )

    # Then: this decision is identical; the following month can train on that return.
    assert original.trained_months[first_model] == 60
    assert original.predictions[first_model] == changed.predictions[first_model]
    assert original.alphas[first_model] == changed.alphas[first_model]
    assert original.predictions[next_month] != changed.predictions[next_month]
    assert original.schedule["2000-04"] == {"SPY": 0.4, "QQQ": 0.4, "BIL": 0.2}


def test_ridge_buys_the_two_assets_with_highest_predicted_returns() -> None:
    # Given: past observed monthly TLT and GLD gains exceed flat SPY and QQQ.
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
        buy = int(closes.searchsorted(funding, side="right"))
        krw.iloc[buy, 2:4] = [0.03, 0.01]
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})

    # When: sufficient completed labels permit the first ML allocation.
    result = monthly_ridge_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01"
    )
    first_model = next(iter(result.predictions))

    # Then: predicted leaders receive 40% each, with fixed 20% BIL.
    assert result.schedule[first_model] == {"TLT": 0.4, "GLD": 0.4, "BIL": 0.2}
