import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies import qqq_quarter_tail
from omq.strategies.training_data import RidgePanel, monthly_samples


@pytest.fixture(scope="module")
def panel() -> RidgePanel:
    days = pd.bdate_range("1999-09-01", "2007-12-31")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"],
    )
    krw = usd.copy()
    for month in pd.date_range("2000-01-01", "2007-11-01", freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        krw.iloc[int(closes.searchsorted(funding, side="right")), 1] = -0.04
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    return RidgePanel(usd, krw, fx, rates)


def test_quarter_tail_excludes_late_label_and_current_buy_close(panel: RidgePanel) -> None:
    # Given: every mature three-month QQQ outcome is a loss beyond 10%.
    original = qqq_quarter_tail.quarterly_qqq_tail_weights(
        panel, "2000-01-01", "2007-12-01",
    )
    samples = monthly_samples(panel, "2000-01-01", "2007-12-01", horizon_months=3)
    first = original.first_model_month
    index = list(samples.months.strftime("%Y-%m")).index(first)
    funding = samples.fundings[index]
    buy = int(panel.krw_returns.index.searchsorted(funding, side="right"))
    altered = panel.krw_returns.copy()
    altered.iloc[buy, 1] = 0.8

    # When: an outcome at the current, not-yet-observed US buy close changes.
    changed = qqq_quarter_tail.quarterly_qqq_tail_weights(
        RidgePanel(panel.usd_returns, altered, panel.fx, panel.rates),
        "2000-01-01", "2007-12-01",
    )

    # Then: the three-month label ending today is excluded at KST funding.
    assert len(samples.available(index)) == 60
    assert index - 3 not in samples.available(index)
    assert original.schedule["2000-01"] == {
        "SPY": 0.4, "GLD": 0.2, "BIL": 0.4,
    }
    assert original.schedule[first] == {"BIL": 1.0}
    assert changed.probabilities[first] == original.probabilities[first]
    assert changed.frequencies[first] == original.frequencies[first]
    assert changed.schedule[first] == original.schedule[first]


def test_quarter_tail_keeps_decision_for_three_fundings(panel: RidgePanel) -> None:
    # Given: the first trainable decision is defensive.
    result = qqq_quarter_tail.quarterly_qqq_tail_weights(
        panel, "2000-01-01", "2007-12-01",
    )
    first = pd.Timestamp(result.first_model_month + "-01")
    months = [
        f"{first + pd.DateOffset(months=offset):%Y-%m}"
        for offset in (1, 2, 3)
    ]

    # When: three successive monthly fundings occur.
    held = [result.schedule[month] for month in months[:2]]

    # Then: two buys retain the decision; the third has a fresh forecast.
    assert held == [result.schedule[result.first_model_month]] * 2
    assert all(month not in result.probabilities for month in months[:2])
    assert months[2] in result.probabilities


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.5, {"QQQ": 0.9, "BIL": 0.1}),
        (float(np.nextafter(0.5, np.inf)), {"BIL": 1.0}),
    ],
)
def test_quarter_tail_only_switches_strictly_above_half(
    panel: RidgePanel,
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
    expected: dict[str, float],
) -> None:
    # Given: both event classes exist in the completed labels.
    altered = panel.krw_returns.copy()
    altered.iloc[:, 1] = 0.0
    for month in pd.date_range("2000-01-01", "2006-12-01", freq="6MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        buy = int(altered.index.searchsorted(funding, side="right"))
        altered.iloc[buy, 1] = -0.2

    class FixedProbability:
        def __init__(self, **_parameters: float | int) -> None:
            pass

        def fit(self, _features: np.ndarray, _labels: np.ndarray) -> None:
            pass

        def predict_proba(self, features: np.ndarray) -> np.ndarray:
            return np.tile([1 - probability, probability], (len(features), 1))

    monkeypatch.setattr(qqq_quarter_tail, "ExtraTreesClassifier", FixedProbability)

    # When: the forecast lies at or just above the fixed 0.5 threshold.
    result = qqq_quarter_tail.quarterly_qqq_tail_weights(
        RidgePanel(panel.usd_returns, altered, panel.fx, panel.rates),
        "2000-01-01", "2007-12-01",
    )

    # Then: equality remains invested in QQQ90/BIL10.
    assert result.schedule[result.first_model_month] == expected
