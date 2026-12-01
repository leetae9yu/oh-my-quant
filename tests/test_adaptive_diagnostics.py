from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omq.research.adaptive_diagnostics import account_diagnostics, drawdown_episodes, interval_return, rolling_stability
from omq.research.adaptive_types import ASSETS
from tests.test_adaptive_features import bundle


def test_expost_episode_has_correct_peak_trough_recovery_and_owned_increments() -> None:
    dates = pd.date_range("2020-01-02", periods=5, tz="Asia/Seoul")
    initial = dates[0] - pd.Timedelta(days=1)
    returns = pd.Series([.1, -.2, -.1, .25, .2], index=dates)
    episodes = drawdown_episodes(returns, initial)
    assert len(episodes) == 1
    episode = episodes[0]
    assert episode.peak == dates[0]
    assert episode.trough == dates[2]
    assert episode.end == dates[4] and episode.recovered
    assert episode.drawdown == pytest.approx(-.28)
    assert interval_return(returns, episode.peak, episode.trough) == pytest.approx(-.28)
    assert interval_return(returns, episode.trough, episode.end) == pytest.approx(.5)


def test_unrecovered_drawdown_is_not_given_a_future_recovery() -> None:
    dates = pd.date_range("2020-01-02", periods=2, tz="Asia/Seoul")
    episode = drawdown_episodes(pd.Series([-.1, .02], index=dates), dates[0] - pd.Timedelta(days=1))[0]
    assert not episode.recovered
    assert episode.trough == dates[0]
    assert episode.end == dates[1]


def test_rolling_denominators_keep_failures_and_separate_cohorts_and_horizons() -> None:
    rows = []
    for first, last, evaluated, passed, full in (
        ("2000-01", "2009-12", True, True, False),
        ("2007-05", "2017-04", False, False, False),
        ("2007-06", "2017-05", True, False, False),
        ("2007-07", "2017-06", True, True, False),
        ("2007-06", "2022-05", True, True, False),
        ("2010-01", "2025-12", True, True, True),
    ):
        rows.append({
            "policy": "P01_W", "first": first, "last": last, "evaluated": evaluated,
            "strict_goal": passed, "full_sample": full, "accounting": "taxed",
            "xirr": .1, "return_margin": .01, "vol_reduction": .01,
            "mdd_improvement": .01, "cvar_improvement": .01,
        })
    result = rolling_stability(pd.DataFrame(rows)).set_index(["cohort", "years"])
    estimated = result.loc[[("2000-01", 10)]].iloc[0]
    assert estimated.registered_windows == 4
    assert estimated.evaluated_windows == 3
    assert estimated.unavailable_windows == 1
    assert estimated.confirmed_fraction_of_all_windows == .5
    assert estimated.fraction_among_evaluated == pytest.approx(2 / 3)
    actual = result.loc[[("2007-06", 10)]].iloc[0]
    assert actual.registered_windows == 2
    assert actual.strict_goal_windows == 1
    assert result.loc[("2007-06", 15), "registered_windows"] == 1


def test_account_diagnostics_roundtrip_preserves_fx_time_fees_and_us_year(tmp_path: Path) -> None:
    dates = pd.DatetimeIndex(["2020-12-31 06:00", "2021-01-01 06:00", "2021-01-05 06:00"], tz="Asia/Seoul")
    inputs = bundle(np.zeros((3, len(ASSETS))), np.zeros((3, len(ASSETS))))
    fx_dates = dates.append(pd.DatetimeIndex([dates[-1] + pd.Timedelta(days=1)]))
    inputs = replace(inputs, native=replace(
        inputs.native, closes=dates,
        fx_index=fx_dates.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        fx_values=np.array([1000., 1100., 1200., 10000.]),
    ))
    (tmp_path / "SPY").mkdir()
    prefix = tmp_path / "SPY/2020-12__2025-12__taxed"
    pd.Series([-.1, .2], index=dates[1:]).to_csv(prefix.with_suffix(".returns.csv"))
    weights = pd.DataFrame(0., index=dates, columns=ASSETS)
    weights[["SPY", "QLD", "GLD"]] = .2
    weights.to_parquet(prefix.with_suffix(".weights.parquet"))
    pd.DataFrame({
        "krw_weight": .1, "usd_weight": .1, "receivable_weight": .1,
        "pending_sales_weight": .1, "nav_krw": 10000., "tax_reserve_krw": 500.,
    }, index=dates).to_parquet(prefix.with_suffix(".cash.parquet"))
    pd.DataFrame([
        {"at_kst": str(dates[0]), "kind": "buy", "ticker": "SPY", "amount_usd": 101., "fee_usd": 1.},
        {"at_kst": str(dates[1] + pd.Timedelta(minutes=1)), "kind": "sell", "ticker": "SPY", "amount_usd": 198., "fee_usd": 2.},
    ]).to_parquet(prefix.with_suffix(".executions.parquet"))
    records = pd.DataFrame([{
        "policy": "SPY", "first": "2020-12", "full_sample": True,
        "accounting": "taxed", "status": "complete",
    }])
    exposure, annual, crises = account_diagnostics(tmp_path, records, inputs)
    assert exposure.two_sided_traded_notional_krw.iloc[0] == 320000.
    assert exposure.mean_equity_equivalent.iloc[0] == pytest.approx(.6)
    assert exposure.mean_unsettled_weight.iloc[0] == pytest.approx(.2)
    assert annual.year.tolist() == [2020, 2021]
    assert annual.net_twr.tolist() == pytest.approx([-.1, .2])
    assert crises.drawdown_interval_return.iloc[0] == pytest.approx(-.1)
    assert crises.rebound_capture.iloc[0] == pytest.approx(1.)
