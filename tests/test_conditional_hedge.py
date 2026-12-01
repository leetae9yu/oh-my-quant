import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.conditional_hedge import hedge_samples, monthly_conditional_hedge
from omq.strategies.training_data import RidgePanel


def _panel() -> RidgePanel:
    days = pd.bdate_range("1999-12-01", "2007-01-15")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    krw = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "CASH"]
    )
    return RidgePanel(
        usd, krw, pd.Series(1000.0, index=closes),
        pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0}),
    )


def _buy(panel: RidgePanel, month: str) -> int:
    day = pd.Timestamp(month)
    funding = (day + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    return int(panel.usd_returns.index.searchsorted(funding, side="right"))


def test_loss_weighted_target_uses_bil_usd_and_asof_fx_when_cash_is_only_krw_proxy() -> None:
    # Given: one SPY loss day; the CASH proxy differs from BIL and FX rises 1%.
    panel = _panel()
    buy = _buy(panel, "2000-04-01")
    day = buy + 1
    close = panel.usd_returns.index[day]
    panel.krw_returns.at[close, "SPY"] = -0.02
    panel.krw_returns.at[close, "TLT"] = 0.04
    panel.krw_returns.at[close, "GLD"] = -0.01
    panel.krw_returns.at[close, "CASH"] = 0.8
    panel.usd_returns.at[close, "BIL"] = 0.02
    panel.fx.iloc[day:] = 1010.0

    # When: the April funding's following monthly payoff is calculated.
    samples = hedge_samples(panel, "2000-04-01", "2000-06-01")

    # Then: the as-of BIL KRW return is 1.02 * 1.01 - 1, not CASH.
    assert samples.targets[0, 0] == pytest.approx(0.04 - 0.0302)
    assert samples.targets[0, 1] == pytest.approx(-0.01 - 0.0302)


def test_zero_spy_loss_weight_makes_both_targets_zero() -> None:
    # Given: a flat SPY month, even though both hedge returns are positive.
    panel = _panel()
    panel.krw_returns.loc[:, ["TLT", "GLD"]] = 0.1

    # When: the monthly labels are formed.
    samples = hedge_samples(panel, "2000-04-01", "2000-06-01")

    # Then: no loss day means no hedge payoff by definition.
    np.testing.assert_array_equal(samples.targets[0], [0.0, 0.0])


def test_label_matures_only_after_ending_close_and_one_extra_fx_session() -> None:
    # Given: April's outcome ends at May's buy close.
    panel = _panel()
    samples = hedge_samples(panel, "2000-04-01", "2000-07-01")
    may_buy = _buy(panel, "2000-05-01")

    # When: May and June funding sample eligibility is checked.
    may = samples.available(1)
    june = samples.available(2)

    # Then: even the extra FX session occurs after May funding, but before June.
    assert samples.label_ends[0] == panel.usd_returns.index[may_buy + 1]
    assert 0 not in may
    assert 0 in june


def test_future_close_fx_and_yield_cannot_change_current_funded_decision() -> None:
    # Given: a model-trained month with later observations modified substantially.
    panel = _panel()
    first = "2000-04-01"
    last = "2006-12-01"
    original = monthly_conditional_hedge(panel, first, last)
    month = next(key for key, count in original.trained_months.items() if count >= 60)
    buy = _buy(panel, month + "-01")
    future = panel.usd_returns.index[buy:]
    panel.usd_returns.loc[future, "SPY"] = -0.4
    panel.krw_returns.loc[future, "SPY"] = -0.4
    panel.krw_returns.loc[future, "TLT"] = 0.5
    panel.fx.iloc[buy - 1:] = 2500.0
    after = panel.usd_returns.index[buy - 1].tz_convert("America/New_York").date()
    panel.rates.loc[panel.rates["date"] >= pd.Timestamp(after), "20 Yr"] = 15.0

    # When: the full updated panel is fitted again.
    changed = monthly_conditional_hedge(panel, first, last)

    # Then: neither its prediction nor its actual allocation uses future data.
    assert original.trained_months[month] == 60
    assert changed.predictions[month] == original.predictions[month]
    assert changed.schedule[month] == original.schedule[month]
