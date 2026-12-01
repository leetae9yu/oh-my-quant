import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.qqq_risk import monthly_qqq_risk
from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel


def test_classifier_cannot_see_a_crash_after_funding() -> None:
    # Given: 60 completed flat monthly labels and a future QQQ buy-close crash.
    days = pd.bdate_range("1999-12-01", "2006-12-29")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    krw = usd.copy()
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    original = monthly_qqq_risk(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01"
    )
    first_model = next(iter(original.probabilities))
    funding = (
        (pd.Timestamp(first_model + "-01") + pd.offsets.BDay(0))
        .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    )
    krw.iloc[int(closes.searchsorted(funding, side="right")), 1] = -0.8

    # When: the full input contains information published after this month's funding.
    changed = monthly_qqq_risk(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01"
    )

    # Then: the current decision is unchanged and warmup uses the known rule.
    assert first_model == "2005-05"
    assert changed.probabilities[first_model] == original.probabilities[first_model]
    assert changed.schedule[first_model] == {"QQQ": 1.0}
    assert changed.schedule["2000-04"] == monthly_regime_weights(
        usd["SPY"], "2000-04-01", "2000-04-01"
    )["2000-04"]


def test_consistent_prior_qqq_crashes_move_new_cash_to_bil() -> None:
    # Given: repeated completed monthly QQQ losses below the predefined -5% label.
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
        krw.iloc[int(closes.searchsorted(funding, side="right")), 1] = -0.1
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})

    # When: enough labels have accrued to train.
    result = monthly_qqq_risk(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2006-12-01"
    )

    # Then: the risky asset is not bought with new contributions.
    assert result.schedule[next(iter(result.probabilities))] == {"BIL": 1.0}
