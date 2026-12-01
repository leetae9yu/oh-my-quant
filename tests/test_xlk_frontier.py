import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.data.xlk_market import with_observed_xlk


def test_observed_xlk_dividend_has_a_single_dated_receivable() -> None:
    days = pd.bdate_range("2004-11-25", "2005-02-15")
    closes = kst_closes(days)
    baseline = pd.DataFrame(0.0, index=closes, columns=["SPY", "QQQ"])
    daily = pd.DataFrame({
        "date": days, "retx": 0.0, "ret": 0.0,
    })
    ex_date = pd.Timestamp("2004-12-17")
    pay_date = pd.Timestamp("2005-01-31")
    day = int(days.searchsorted(ex_date))
    daily.loc[day, "ret"] = 0.01
    payouts = pd.DataFrame({
        "ex_date": [ex_date, ex_date],
        "pay_date": [pay_date, pay_date],
    })

    market = with_observed_xlk(
        baseline, baseline, pd.Series(1000.0, index=closes), {}, daily, payouts
    )

    asset = market.tickers.index("XLK")
    close = int(market.closes.searchsorted(kst_closes(pd.DatetimeIndex([ex_date]))[0]))
    assert market.dividend[close, asset] == pytest.approx(0.01)
    assert market.payment[(close, asset)] == kst_closes(pd.DatetimeIndex([pay_date]))[0]

    extra = pd.concat([
        pd.DataFrame({"date": [pd.Timestamp("2004-11-24")], "retx": [0.0], "ret": [0.0]}),
        daily,
    ], ignore_index=True)
    assert with_observed_xlk(
        baseline, baseline, pd.Series(1000.0, index=closes), {}, extra, payouts
    ).closes.equals(market.closes)

    with pytest.raises(ValueError, match="1 required panel sessions"):
        _ = with_observed_xlk(
            baseline, baseline, pd.Series(1000.0, index=closes),
            {}, daily.iloc[:-1], payouts,
        )
