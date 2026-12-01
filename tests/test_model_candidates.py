import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket, make_market
from omq.strategies.model_candidates import qld_vol_target, trend_hedge_glide

DAYS = pd.bdate_range("2019-01-01", "2020-12-31")
CLOSES = kst_closes(DAYS)


def _market(qld_vol: float) -> PortfolioMarket:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(0.0, index=CLOSES, columns=["QQQ", "QLD", "GLD", "TLT", "BIL"])
    frame["QLD"] = rng.normal(0, qld_vol / np.sqrt(252), len(CLOSES))
    frame["GLD"] = 0.0005
    frame["TLT"] = -0.0005
    return make_market(frame, frame, pd.Series(1000.0, index=CLOSES), {})


def test_vol_target_scales_qld_down_when_volatile() -> None:
    calm = qld_vol_target(_market(0.10), "2020-01-01", "2020-01-01", 0.16, 0.7)
    wild = qld_vol_target(_market(0.80), "2020-01-01", "2020-01-01", 0.16, 0.7)

    assert calm["2020-01"]["QLD"] == pytest.approx(0.7)
    assert wild["2020-01"]["QLD"] == pytest.approx(0.2, abs=0.03)
    assert sum(wild["2020-01"].values()) == pytest.approx(1.0)


def test_quarterly_vol_target_holds_between_updates() -> None:
    schedule = qld_vol_target(_market(0.40), "2020-01-01", "2020-06-01", 0.16, 0.7)

    assert schedule["2020-02"] == schedule["2020-01"]
    assert schedule["2020-03"] == schedule["2020-01"]


def test_trend_glide_picks_the_rising_hedge() -> None:
    schedule = trend_hedge_glide(_market(0.2), "2020-01-01", "2020-01-01")

    assert schedule["2020-01"] == pytest.approx({"QQQ": 0.4, "GLD": 0.6})
