import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.strategies.cpu_models import ModelRun
from omq.strategies.horizon_models import (
    monthly_horizon_weights,
    qqq_hurdle_schedule,
    qqq_relative_gate_schedule,
    qqq_skill_gate_schedule,
    rate_shock_guard,
)
from omq.strategies.training_data import MonthlySamples, RidgePanel


def test_quarterly_twelve_month_forecast_uses_matured_labels_only() -> None:
    # Given: 12-month QQQ gains and a late shock after current KST funding.
    days = pd.bdate_range("1999-12-01", "2008-12-31")
    closes = kst_closes(days)
    usd = pd.DataFrame(
        0.0, index=closes, columns=["SPY", "QQQ", "TLT", "GLD", "BIL"]
    )
    krw = usd.copy()
    for month in pd.date_range("2000-04-01", "2008-11-01", freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        krw.iloc[int(closes.searchsorted(funding, side="right")), 1] = 0.02
    fx = pd.Series(1000.0, index=closes)
    rates = pd.DataFrame({"date": days, "3 Mo": 3.0, "20 Yr": 5.0})
    original = monthly_horizon_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2008-12-01"
    )
    first = original.first_model_month
    funding = (
        (pd.Timestamp(first + "-01") + pd.offsets.BDay(0))
        .tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
    )
    krw.iloc[int(closes.searchsorted(funding, side="right")), 3] = 0.8

    # When: the panel contains a future GLD buy-close shock.
    changed = monthly_horizon_weights(
        RidgePanel(usd, krw, fx, rates), "2000-04-01", "2008-12-01"
    )

    # Then: it cannot change the first forecast or its current allocation.
    assert original.predictions[first] == changed.predictions[first]
    assert original.schedule[first] == {"QQQ": 1.0}
    assert changed.schedule[first] == original.schedule[first]
    after = pd.Timestamp(first + "-01") + pd.offsets.MonthBegin(1)
    assert changed.schedule[f"{after:%Y-%m}"] == changed.schedule[first]


def test_qqq_hurdle_avoids_small_forecast_rotation_and_keeps_cold_start() -> None:
    # Given: SPY's forecast beats QQQ by 8pp, then GLD beats it by 15pp.
    result = ModelRun(
        schedule={
            "2000-01": {"SPY": 0.4, "QQQ": 0.4, "GLD": 0.2},
            "2006-01": {"SPY": 1.0},
            "2006-02": {"SPY": 1.0},
            "2006-04": {"GLD": 1.0},
        },
        predictions={
            "2006-01": (0.18, 0.10, 0.0, 0.0),
            "2006-04": (0.0, 0.10, 0.0, 0.25),
        },
        means={}, targets={}, first_model_month="2006-01",
    )

    # When: a fixed 10pp hurdle controls taxable rotation.
    schedule = qqq_hurdle_schedule(result)

    # Then: initial allocation stays intact; marginal alpha does not trigger a sale.
    assert schedule["2000-01"] == result.schedule["2000-01"]
    assert schedule["2006-01"] == {"QQQ": 1.0}
    assert schedule["2006-02"] == {"QQQ": 1.0}
    assert schedule["2006-04"] == {"GLD": 1.0}


def test_relative_strength_confirmation_uses_prior_closes_only() -> None:
    # Given: the model forecasts GLD ahead of QQQ by 15pp.
    result = ModelRun(
        schedule={"2025-02": {"GLD": 1.0}},
        predictions={"2025-02": (0.0, 0.1, 0.0, 0.25)},
        means={}, targets={}, first_model_month="2025-02",
    )
    closes = kst_closes(pd.bdate_range("2024-10-01", "2025-03-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["SPY", "QQQ"])
    prior = closes.get_indexer(kst_closes(pd.DatetimeIndex(["2025-01-20"])))[0]
    buy_day = closes.get_indexer(kst_closes(pd.DatetimeIndex(["2025-02-03"])))[0]
    returns.iloc[prior, 0] = 0.1
    returns.iloc[buy_day, 1] = 0.9

    # When: the current US buy-day price jumps after KST funding.
    schedule = qqq_relative_gate_schedule(result, returns)
    stronger_qqq = returns.copy()
    stronger_qqq.iloc[prior, 0] = 0
    stronger_qqq.iloc[prior, 1] = 0.1
    competing = qqq_relative_gate_schedule(result, stronger_qqq)

    # Then: only the completed relative-strength comparison can veto GLD.
    assert schedule["2025-02"] == {"GLD": 1.0}
    assert competing["2025-02"] == {"QQQ": 1.0}


def test_rate_shock_guard_ignores_buy_day_yield_publication() -> None:
    # Given: a Treasury yield jump before February and another on its US buy day.
    days = pd.bdate_range("2024-10-01", "2025-03-10")
    closes = kst_closes(days)
    usd = pd.DataFrame(0.0, index=closes, columns=["SPY", "QQQ"])
    rate = pd.DataFrame({"date": days, "20 Yr": 4.0})
    prior = days.get_indexer(pd.DatetimeIndex(["2025-01-20"]))[0]
    buy_day = days.get_indexer(pd.DatetimeIndex(["2025-02-03"]))[0]
    rate.loc[prior:, "20 Yr"] = 4.6
    rate.loc[buy_day:, "20 Yr"] = 5.6
    result = ModelRun(
        schedule={}, predictions={}, means={}, targets={},
        first_model_month="2025-02",
    )
    panel = RidgePanel(usd, usd, pd.Series(1000.0, index=closes), rate)

    # When: the February KST funding decision uses a lagged yield observation.
    guarded = rate_shock_guard(
        result, panel, {"2025-02": {"QQQ": 0.9, "BIL": 0.1}}
    )
    changed = rate.copy()
    changed.loc[prior:buy_day - 1, "20 Yr"] = 4.0
    future_only = rate_shock_guard(
        result, RidgePanel(usd, usd, panel.fx, changed),
        {"2025-02": {"QQQ": 0.9, "BIL": 0.1}},
    )

    # Then: the completed prior shock triggers, but the buy-day spike cannot.
    assert guarded["2025-02"] == {"BIL": 1.0}
    assert future_only["2025-02"] == {"QQQ": 0.9, "BIL": 0.1}


def test_skill_gate_only_scores_labels_finished_before_the_decision() -> None:
    # Given: twelve successful old GLD-relative predictions and one
    # unobserved later forecast that must not influence the current decision.
    months = pd.date_range("2020-01-01", "2022-02-01", freq="MS")
    fundings = [
        (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
        + pd.Timedelta(hours=9)
        for month in months
    ]
    keys = [f"{month:%Y-%m}" for month in months]
    targets = np.zeros((len(months), 4))
    label_ends: list[pd.Timestamp | None] = [None] * len(months)
    predictions = {}
    means = {}
    for i in range(12):
        predictions[keys[i]] = (0.0, 0.0, 0.0, 0.2)
        means[keys[i]] = (0.0, 0.0, 0.0, 0.0)
        targets[i, 3] = 0.2
        label_ends[i] = fundings[i + 12] + pd.Timedelta(days=1)
    pending = keys.index("2021-12")
    predictions[keys[pending]] = (0.0, 0.0, 0.0, 0.2)
    means[keys[pending]] = (0.0, 0.0, 0.0, 0.0)
    targets[pending, 3] = -1.0
    label_ends[pending] = pd.Timestamp("2022-12-02 05:00", tz="Asia/Seoul")
    predictions[keys[-1]] = (0.0, 0.0, 0.0, 0.2)
    means[keys[-1]] = (0.0, 0.0, 0.0, 0.0)
    run = ModelRun(
        schedule={month: {"QQQ": 1.0} for month in keys},
        predictions=predictions, means=means, targets={},
        first_model_month=keys[0],
    )
    samples = MonthlySamples(
        months, fundings, np.zeros((len(months), 1)), targets, label_ends
    )

    # When: a not-yet-matured GLD loss is arbitrarily changed in the panel.
    original = qqq_skill_gate_schedule(run, samples)
    targets[pending, 3] = 1.0
    future_changed = qqq_skill_gate_schedule(run, samples)

    # Then: the decision is identical; bad completed forecasts veto rotation.
    assert original[keys[-1]] == {"GLD": 1.0}
    assert future_changed[keys[-1]] == original[keys[-1]]
    targets[:12, 3] = 0.0
    assert qqq_skill_gate_schedule(run, samples)[keys[-1]] == {"QQQ": 1.0}
