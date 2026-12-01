import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.hedge_routing import (
    dry_powder_schedule, glide_schedule, hedge_trend_schedule, rate_regime_schedule,
)

DAYS = pd.bdate_range("2019-01-01", "2020-12-31")
CLOSES = kst_closes(DAYS)


def test_rate_regime_ignores_the_funding_day_yield() -> None:
    # Given: 2Y yields flat at 1%, then +2pp only on the first US day of 2020-06.
    rates = pd.DataFrame({"date": DAYS, "2 Yr": 1.0})
    rates.loc[rates["date"] >= "2020-06-01", "2 Yr"] = 3.0

    # When
    schedule = rate_regime_schedule(CLOSES, rates, "2020-06-01", "2020-07-01")

    # Then: June funding (KST 09:00 June 1) sees only May's yields; July sees the hike.
    assert schedule["2020-06"] == pytest.approx({"QQQ": 0.8, "GLD": 0.2})
    assert schedule["2020-07"] == pytest.approx({"QQQ": 0.8, "BIL": 0.2})


def test_hedge_trend_prefers_the_stronger_positive_hedge() -> None:
    # Given: GLD rises slowly, TLT faster; both have 200-session positive trends.
    total = pd.DataFrame({"GLD": 0.0005, "TLT": 0.001, "QQQ": 0.0}, index=CLOSES)

    # When
    schedule = hedge_trend_schedule(total, "2020-01-01", "2020-01-01")

    # Then
    assert schedule["2020-01"] == pytest.approx({"QQQ": 0.8, "TLT": 0.2})


def test_dry_powder_deploys_in_drawdown_until_recovery() -> None:
    # Given: QQQ falls 30% in March 2020 and fully recovers in June.
    total = pd.DataFrame({"QQQ": 0.0}, index=CLOSES)
    total.loc[kst_closes(pd.DatetimeIndex(["2020-03-16"]))[0], "QQQ"] = -0.3
    total.loc[kst_closes(pd.DatetimeIndex(["2020-06-15"]))[0], "QQQ"] = 1 / 0.7 - 1

    # When
    schedule = dry_powder_schedule(total, "2020-03-01", "2020-07-01")

    # Then: deployed April and May; June still sees the drawdown; July resets.
    assert [schedule[m] == {"QQQ": 1.0} for m in sorted(schedule)] == [
        False, True, True, True, False,
    ]


def test_glide_reaches_full_qqq_after_the_ramp() -> None:
    schedule = glide_schedule("2000-01-01", "2011-01-01", start_core=0.4, years=10)

    assert schedule["2000-01"]["QQQ"] == pytest.approx(0.4)
    assert schedule["2005-01"]["QQQ"] == pytest.approx(0.7)
    assert schedule["2010-01"] == {"QQQ": 1.0}
    assert np.isclose(sum(schedule["2003-07"].values()), 1.0)


def test_glide_uses_the_month_hedge_sleeve() -> None:
    hedges = {"2000-01": {"TLT": 1.0}, "2000-02": {"BIL": 1.0}}

    schedule = glide_schedule("2000-01-01", "2000-02-01", 0.5, 10, hedges)

    assert schedule["2000-01"] == pytest.approx({"QQQ": 0.5, "TLT": 0.5})
    assert set(schedule["2000-02"]) == {"QQQ", "BIL"}
