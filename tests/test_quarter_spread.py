import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies import quarter_spread
from omq.strategies.ridge_baseline import MIN_TRAIN_MONTHS
from omq.strategies.training_data import RidgePanel, monthly_samples


@pytest.fixture(scope="module")
def panel() -> RidgePanel:
    days = pd.bdate_range("1999-09-01", "2007-12-31")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    krw = usd.copy()
    for month in pd.date_range("2000-01-01", "2007-11-01", freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        krw.iloc[int(closes.searchsorted(funding, side="right")), 3] = 0.03
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    return RidgePanel(usd, krw, fx, rates)


def test_quarterly_spread_ignores_current_buy_close_when_funding(panel: RidgePanel) -> None:
    # Given: completed three-month GLD labels favor rotation after the SPY cold start.
    original = quarter_spread.quarterly_spread_weights(
        panel, "2000-01-01", "2007-12-01"
    )
    first = original.first_model_month
    samples = monthly_samples(panel, "2000-01-01", "2007-12-01", horizon_months=3)
    index = list(samples.months.strftime("%Y-%m")).index(first)
    funding = samples.fundings[index]
    buy = int(panel.krw_returns.index.searchsorted(funding, side="right"))
    altered = panel.krw_returns.copy()
    altered.iloc[buy, 1] = 0.8

    # When: the current QQQ buy-close return changes after KST funding.
    changed = quarter_spread.quarterly_spread_weights(
        RidgePanel(panel.usd_returns, altered, panel.fx, panel.rates),
        "2000-01-01", "2007-12-01",
    )

    # Then: 60 completed labels suffice; the still-open label cannot change this order.
    assert len(samples.available(index)) == MIN_TRAIN_MONTHS
    assert original.schedule["2000-01"] == {
        "SPY": 0.4, "GLD": 0.2, "BIL": 0.4,
    }
    assert original.schedule[first] == {"GLD": 0.9, "BIL": 0.1}
    assert changed.predictions[first] == original.predictions[first]
    assert changed.schedule[first] == original.schedule[first]


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        (0.025, {"QQQ": 0.9, "BIL": 0.1}),
        (float(np.nextafter(0.025, np.inf)), {"GLD": 0.9, "BIL": 0.1}),
    ],
)
def test_quarterly_spread_rotates_only_above_exact_hurdle(
    panel: RidgePanel,
    monkeypatch: pytest.MonkeyPatch,
    prediction: float,
    expected: dict[str, float],
) -> None:
    # Given: training labels are real, but the model emits a controlled boundary value.
    class ConstantForecast:
        def __init__(self, **_parameters: float | int) -> None:
            pass

        def fit(self, _features: np.ndarray, _targets: np.ndarray) -> None:
            pass

        def predict(self, features: np.ndarray) -> np.ndarray:
            return np.full(len(features), prediction)

    monkeypatch.setattr(quarter_spread, "HistGradientBoostingRegressor", ConstantForecast)

    # When: the first funded decision has a prediction at or just above 2.5pp.
    result = quarter_spread.quarterly_spread_weights(
        panel, "2000-01-01", "2007-12-01"
    )

    # Then: strict inequality prevents rotation at the exact hurdle.
    assert result.schedule[result.first_model_month] == expected


def test_quarterly_spread_keeps_weights_between_forecasts(panel: RidgePanel) -> None:
    # Given: a completed-label forecast rotates from the cold-start SPY weights.
    result = quarter_spread.quarterly_spread_weights(
        panel, "2000-01-01", "2007-12-01"
    )
    first = pd.Timestamp(result.first_model_month + "-01")
    following = [
        f"{first + pd.DateOffset(months=offset):%Y-%m}"
        for offset in (1, 2, 3)
    ]

    # When: monthly funding occurs twice before the next quarterly refit.
    held = [result.schedule[month] for month in following[:2]]

    # Then: both months retain the prior order; only the third gets a new forecast.
    assert held == [result.schedule[result.first_model_month]] * 2
    assert all(month not in result.predictions for month in following[:2])
    assert following[2] in result.predictions
