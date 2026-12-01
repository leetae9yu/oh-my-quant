"""Causal maturity and quarterly allocation checks for volatility expansion."""

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.risk_switch import monthly_regime_weights
from omq.strategies.training_data import RidgePanel
from omq.strategies.vol_expansion import monthly_vol_expansion_weights


def _panel() -> RidgePanel:
    days = pd.bdate_range("1999-09-01", "2008-12-31")
    closes = kst_closes(days)
    tickers = ["SPY", "QQQ", "TLT", "GLD", "BIL"]
    values = np.arange(len(closes))
    usd = pd.DataFrame(0.0, index=closes, columns=tickers)
    usd["SPY"] = 0.004 * np.sin(values * 0.41)
    usd["QQQ"] = 0.009 * np.sin(values * 0.73)
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    return RidgePanel(usd, usd.copy(), fx, rates)


def test_forecast_excludes_current_us_close_and_unmatured_labels() -> None:
    # Given: a complete history and a first fitted month with an upcoming US close.
    panel = _panel()
    original = monthly_vol_expansion_weights(panel, "2000-01-01", "2008-12-01")
    first = next(iter(original.predictions))
    funding = (
        (pd.Timestamp(first + "-01") + pd.offsets.BDay(0))
        .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    )
    closes = pd.DatetimeIndex(panel.krw_returns.index)
    buy = int(closes.searchsorted(funding, side="right"))
    changed_usd = panel.usd_returns.copy()
    changed_krw = panel.krw_returns.copy()
    changed_usd.loc[closes[buy], "QQQ"] = 0.8
    changed_krw.loc[closes[buy], "QQQ"] = 0.8

    # When: the as-yet-unknown US close changes in both predictors and labels.
    changed = monthly_vol_expansion_weights(
        RidgePanel(changed_usd, changed_krw, panel.fx, panel.rates),
        "2000-01-01", "2008-12-01",
    )

    # Then: the funding forecast is unchanged even though its future label changes.
    assert original.trained_months[first] == changed.trained_months[first]
    assert original.predictions[first] == changed.predictions[first]
    assert original.schedule[first] == changed.schedule[first]
    assert original.targets[first] != changed.targets[first]
    assert original.trained_months[first] == sum(
        month < first and end < funding
        for month, end in original.label_ends.items()
    )


def test_sixty_matured_labels_then_quarterly_refit_and_hold() -> None:
    # Given: a long volatile daily panel with enough 63-session future labels.
    panel = _panel()

    # When: the full monthly schedule is forecast once.
    result = monthly_vol_expansion_weights(panel, "2000-01-01", "2008-12-01")

    # Then: exactly 60 matured labels precede the first fit; two months hold.
    first = next(iter(result.predictions))
    months = list(result.schedule)
    index = months.index(first)
    assert result.trained_months[first] >= 60
    assert result.trained_months[months[index - 1]] < 60
    assert all(month not in result.predictions for month in months[:index])
    assert months[index + 1] not in result.predictions
    assert months[index + 2] not in result.predictions
    assert months[index + 3] in result.predictions
    assert result.schedule[months[index + 1]] == result.schedule[first]
    assert result.schedule[months[index + 2]] == result.schedule[first]
    assert result.schedule["2000-01"] == monthly_regime_weights(
        panel.usd_returns["SPY"], "2000-01-01", "2000-01-01"
    )["2000-01"]
