from dataclasses import replace

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.research.retail_market import RetailMarket, TICKERS
from omq.research.retail_replay import RetailInputs, RetailJob, retail_plan
from omq.engine.portfolio_dca import make_market
from scripts.run_regime_mapping import Accounting, Window
from scripts.run_retail_risk_program import jobs_for_retail


def test_weekly_window_excludes_decisions_executing_after_liquidation() -> None:
    # Given: Monday May 31 is a US holiday, its next execution is June 1.
    days = pd.bdate_range("2021-04-28", "2021-06-04").difference(pd.DatetimeIndex(["2021-05-31"]))
    closes = kst_closes(days)
    returns = pd.DataFrame(0.0, index=closes, columns=TICKERS)
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    retail = RetailMarket(
        market, market.price, np.zeros_like(market.price), np.zeros_like(market.price),
        np.ones_like(market.price), (), (), {}, 0, 0,
    )
    dates = pd.date_range("2021-05-03", "2021-05-31", freq="W-MON").tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    bundle = RetailInputs(retail, {"F_expanded_weekly": {at: {"SPY": 1.0} for at in dates}})
    job = RetailJob("F_expanded_weekly", Window("test", "2021-05-01", "2021-05-01"))
    # When
    plan = retail_plan(job, bundle)
    # Then
    assert plan.decision_dates == tuple(dates[:-1])
    assert plan.monthly_krw == 500_000


def test_whole_share_and_high_cost_controls_keep_separate_contracts() -> None:
    # Given: benchmark construction does not need a discretionary schedule.
    days = kst_closes(pd.bdate_range("2021-04-28", "2021-06-04"))
    returns = pd.DataFrame(0.0, index=days, columns=TICKERS)
    market = make_market(returns, returns, pd.Series(1000.0, index=days), {})
    retail = RetailMarket(market, market.price, market.price, market.price, np.ones_like(market.price), (), (), {}, 0, 0)
    bundle = RetailInputs(retail, {})
    job = RetailJob("SPY", Window("full", "2021-05-01", "2021-05-01"))
    # When
    whole = retail_plan(replace(job, sensitivity="whole10"), bundle)
    cost = retail_plan(replace(job, sensitivity="cost30bps"), bundle)
    gross = retail_plan(replace(job, sensitivity="cost30bps", accounting=Accounting.GROSS), bundle)
    # Then
    assert not whole.fractional_shares and whole.min_trade_usd == 10
    assert cost.fractional_shares and cost.transaction_cost == 0.003
    assert gross.transaction_cost == gross.fx_spread == gross.capital_gains_rate == 0


def test_retail_job_grid_keeps_all_windows_and_matched_controls() -> None:
    # Given / When
    full = jobs_for_retail(True)
    all_jobs = jobs_for_retail(False)
    # Then
    assert len(full) == 45
    assert len(all_jobs) == 665
    assert all(job.window.horizon == "full" for job in all_jobs if job.sensitivity != "base")
    assert {job.candidate for job in full} == {
        "SPY", "QQQ", "F_base_monthly", "F_expanded_monthly", "F_expanded_weekly",
    }
