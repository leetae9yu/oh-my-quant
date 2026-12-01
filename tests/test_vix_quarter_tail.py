import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.training_data import RidgePanel, monthly_samples
from omq.strategies.vix_quarter_tail import (
    VixCoverageError, quarterly_vix_tail_weights, vix_features,
)


@pytest.fixture(scope="module")
def panel() -> RidgePanel:
    days = pd.bdate_range("1999-09-01", "2007-12-31")
    closes = kst_closes(days)
    usd = pd.DataFrame(0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"])
    krw = usd.copy()
    for month in pd.date_range("2000-01-01", "2007-11-01", freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        krw.iloc[int(closes.searchsorted(funding, side="right")), 1] = (
            -0.2 if month.month in (1, 7) else 0.04
        )
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    return RidgePanel(usd, krw, fx, rates)


@pytest.fixture(scope="module")
def vix() -> pd.Series:
    days = pd.bdate_range("1999-09-01", "2007-12-31")
    return pd.Series(15.0 + np.arange(len(days)) / 1000, index=days)


def test_vix_close_after_lag_cannot_change_decision(
    panel: RidgePanel, vix: pd.Series,
) -> None:
    # Given: a trained refit and the buy-2 VIX observation.
    first, last = "2000-01-01", "2007-12-01"
    baseline = quarterly_vix_tail_weights(panel, first, last, vix)
    samples = monthly_samples(panel, first, last, horizon_months=3)
    index = list(samples.months.strftime("%Y-%m")).index(baseline.first_model_month)
    closes = pd.DatetimeIndex(panel.usd_returns.index)
    buy = int(closes.searchsorted(samples.fundings[index], side="right"))
    not_visible = closes[buy - 1].tz_convert("America/New_York").date()
    changed = vix.copy()
    changed.iloc[int(vix.index.searchsorted(pd.Timestamp(not_visible)))] = 1000.0

    # When: only the not-yet-visible VIX close changes.
    after = quarterly_vix_tail_weights(panel, first, last, changed)

    # Then: neither the current forecast nor its two held buys can change.
    month = baseline.first_model_month
    assert after.probabilities[month] == baseline.probabilities[month]
    assert after.schedule[month] == baseline.schedule[month]
    assert after.schedule[f"{pd.Timestamp(month) + pd.DateOffset(months=1):%Y-%m}"] == (
        baseline.schedule[f"{pd.Timestamp(month) + pd.DateOffset(months=1):%Y-%m}"]
    )


def test_vix_uses_buy_minus_two_and_prior_21_vix_sessions(
    panel: RidgePanel, vix: pd.Series,
) -> None:
    # Given: known VIX closes indexed by US session date.
    samples = monthly_samples(panel, "2000-01-01", "2000-01-01", horizon_months=3)
    closes = pd.DatetimeIndex(panel.usd_returns.index)
    buy = int(closes.searchsorted(samples.fundings[0], side="right"))
    day = closes[buy - 2].tz_convert("America/New_York").normalize().tz_localize(None)
    position = int(vix.index.searchsorted(day))

    # When: features are built for the first funding.
    features = vix_features(panel, "2000-01-01", "2000-01-01", vix)

    # Then: the VIX inputs are the last conservative close and its 21-session change.
    assert features.shape == (1, 10)
    np.testing.assert_array_equal(features[0, :8], samples.features[0])
    assert features[0, 8] == vix.iloc[position]
    assert features[0, 9] == pytest.approx(vix.iloc[position] / vix.iloc[position - 21] - 1)


def test_unmatured_three_month_label_excluded_at_funding(
    panel: RidgePanel, vix: pd.Series,
) -> None:
    # Given: a refit whose three-month outcome ending near funding is still unknown.
    first, last = "2000-01-01", "2007-12-01"
    baseline = quarterly_vix_tail_weights(panel, first, last, vix)
    samples = monthly_samples(panel, first, last, horizon_months=3)
    index = list(samples.months.strftime("%Y-%m")).index(baseline.first_model_month)
    buy = int(panel.krw_returns.index.searchsorted(samples.fundings[index], side="right"))
    altered = panel.krw_returns.copy()
    altered.iloc[buy, 1] = -0.9

    # When: the current US buy close's outcome changes.
    after = quarterly_vix_tail_weights(
        RidgePanel(panel.usd_returns, altered, panel.fx, panel.rates),
        first, last, vix,
    )

    # Then: the current fit excludes the not-yet-observed label.
    assert index - 3 not in samples.available(index)
    assert after.probabilities[baseline.first_model_month] == (
        baseline.probabilities[baseline.first_model_month]
    )


def test_missing_historical_vix_coverage_rejected(
    panel: RidgePanel, vix: pd.Series,
) -> None:
    # Given: a VIX series starting after the first funding's lagged close.
    truncated = vix.loc["2000-02-01":]

    # When: the same monthly sample window needs January's VIX history.
    with pytest.raises(VixCoverageError):
        vix_features(panel, "2000-01-01", "2000-12-01", truncated)

    # Then: there is no silently carried-back VIX value.


def test_missing_buy_minus_two_vix_close_rejected(
    panel: RidgePanel, vix: pd.Series,
) -> None:
    # Given: full endpoints but a missing close needed for the first funding.
    samples = monthly_samples(panel, "2000-01-01", "2000-01-01", horizon_months=3)
    closes = pd.DatetimeIndex(panel.usd_returns.index)
    buy = int(closes.searchsorted(samples.fundings[0], side="right"))
    day = closes[buy - 2].tz_convert("America/New_York").normalize().tz_localize(None)
    missing = vix.drop(day)

    # When: an as-of lookup would otherwise silently reuse the preceding close.
    with pytest.raises(VixCoverageError):
        vix_features(panel, "2000-01-01", "2000-01-01", missing)

    # Then: a missing historically required close is never forward-filled.
