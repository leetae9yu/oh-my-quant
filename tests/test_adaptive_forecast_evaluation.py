from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omq.research.adaptive_features import FeaturePanel
from omq.research.adaptive_forecast_evaluation import forecast_diagnostics, moment_scores
from omq.research.adaptive_signal_io import save_signals
from omq.research.adaptive_types import ASSETS, PreparedSignals
from tests.test_adaptive_features import bundle


def test_nonpositive_moment_prediction_is_not_silently_floored_or_dropped() -> None:
    mse, score, invalid = moment_scores(np.array([0., 2.]), np.array([1., 2.]))
    assert mse == .5
    assert np.isnan(score)
    assert invalid == 1


def test_moment_score_matches_independent_log_and_ratio_terms() -> None:
    mse, score, invalid = moment_scores(np.array([1., 4.]), np.array([2., 3.]))
    assert mse == 1
    assert score == pytest.approx((2 + np.log(4) + .75) / 2)
    assert invalid == 0


def test_cached_forecasts_use_only_paired_ready_finite_mature_labels(tmp_path: Path) -> None:
    shape = (26, len(ASSETS))
    inputs = bundle(np.zeros(shape), np.zeros(shape))
    inputs = replace(inputs, native=replace(
        inputs.native, closes=pd.bdate_range("2000-01-03", periods=26, tz="Asia/Seoul"),
    ))
    spy, qqq, gld = ASSETS.index("SPY"), ASSETS.index("QQQ"), ASSETS.index("GLD")
    labels = np.full(shape, np.nan)
    labels[:, spy] = 0
    labels[:5, qqq] = [.5, 1., 2., np.nan, 9.]
    labels[0, gld] = .25
    ends = np.full(26, -1, dtype=np.int64)
    ends[:4] = [22, 23, 24, 25]
    features = FeaturePanel(
        np.zeros((*shape, 13)), labels, np.zeros(shape), np.zeros(shape), ends,
    )
    predicted, reference = np.full(shape, np.nan), np.full(shape, np.nan)
    predicted[:, qqq], reference[:, qqq] = 9., 0.
    predicted[0, qqq] = .75
    predicted[0, gld], reference[0, gld] = .5, 0.
    reference[2, qqq] = np.nan
    ready = np.ones(26, dtype=np.bool_)
    control_ready = ready.copy()
    control_ready[1] = False
    weights = np.zeros((26, len(ASSETS) + 1))
    weights[:, -1] = 1
    pair = (
        PreparedSignals("P01", weights, ready, ready, {"residual_mean": predicted}),
        PreparedSignals("C_P01", weights, ready, control_ready, {"residual_mean": reference}),
    )
    save_signals(tmp_path, pair, "fixture")

    result = forecast_diagnostics(inputs, features, tmp_path, "fixture")
    scores = result[result.metric.eq("relative_return_mse")].set_index(["model", "asset"])
    assert len(scores) == 4
    assert scores.observations.tolist() == [1, 1, 1, 1]
    assert scores.loc[("P01", "QQQ"), "value"] == pytest.approx(.0625)
    assert scores.loc[("C_P01", "QQQ"), "value"] == pytest.approx(.25)
    ranks = result[result.metric.eq("relative_return_rank_spearman")]
    assert ranks.observations.tolist() == [1, 0]
    assert ranks.value.iloc[0] == pytest.approx(1.)
    assert ranks.value.isna().tolist() == [False, True]
    unavailable = result[result.status.eq("preparation_unavailable")]
    assert set(unavailable.model) == {"P02", "P03", "P04", "P06", "P14"}


def test_pair_log_loss_keeps_ties_and_utility_selection_uses_alphabetical_ties(tmp_path: Path) -> None:
    shape = (26, len(ASSETS))
    inputs = bundle(np.zeros(shape), np.zeros(shape))
    inputs = replace(inputs, native=replace(
        inputs.native, closes=pd.bdate_range("2000-01-03", periods=26, tz="Asia/Seoul"),
    ))
    indices = [ASSETS.index(name) for name in ("SPY", "QQQ", "GLD", "EFA")]
    target = np.full(shape, np.nan)
    target[0, indices] = [.4, .4, -.4, 0.]
    ends = np.full(26, -1, dtype=np.int64)
    ends[0] = 22
    features = FeaturePanel(
        np.zeros((*shape, 13)), target, np.zeros(shape), np.zeros(shape), ends,
    )
    ready = np.zeros(26, dtype=np.bool_)
    ready[0] = True
    treatment, control = np.full(shape, np.nan), np.full(shape, np.nan)
    treatment[0, indices], control[0, indices] = 0., [.04, .03, .02, .01]
    weights = [np.full((26, len(ASSETS) + 1), np.nan) for _ in range(2)]
    for arm, selected in enumerate((indices[1:], indices[:3])):
        weights[arm][0] = 0
        weights[arm][0, selected] = 1 / 3
    save_signals(tmp_path, (
        PreparedSignals("P04", weights[0], ready, ready, {"ranking_score": treatment}),
        PreparedSignals("C_P04", weights[1], ready, ready, {"ranking_score": control}),
    ), "fixture")
    result = forecast_diagnostics(inputs, features, tmp_path, "fixture")
    loss = result[result.metric.eq("origin_mean_pair_log_loss")]
    assert loss.model.tolist() == ["P04"]
    assert loss.value.iloc[0] == pytest.approx(np.log(2))
    gain = result[result.metric.eq("chosen_minus_universe_utility")].set_index("model")
    assert gain.loc["P04", "value"] == pytest.approx(-.1)
    assert gain.loc["C_P04", "value"] == pytest.approx(1 / 30)


def test_quantile_coverage_counts_equal_observations_at_a_mass_point(tmp_path: Path) -> None:
    shape = (26, len(ASSETS))
    inputs = bundle(np.zeros(shape), np.zeros(shape))
    inputs = replace(inputs, native=replace(
        inputs.native, closes=pd.bdate_range("2000-01-03", periods=26, tz="Asia/Seoul"),
    ))
    qqq = ASSETS.index("QQQ")
    labels = np.full(shape, np.nan)
    labels[0, qqq] = 0.
    ends = np.full(26, -1, dtype=np.int64)
    ends[0] = 22
    features = FeaturePanel(
        np.zeros((*shape, 13)), labels, np.zeros(shape), np.zeros(shape), ends,
    )
    ready = np.zeros(26, dtype=np.bool_)
    ready[0] = True
    quantiles, crossing = np.full((*shape, 5), np.nan), np.full(shape, np.nan)
    quantiles[0, qqq], crossing[0, qqq] = 0., 0.
    weights = np.full((26, len(ASSETS) + 1), np.nan)
    weights[0] = 0
    weights[0, -1] = 1
    signal = PreparedSignals("P02", weights, ready, ready, {"quantiles": quantiles, "crossing": crossing})
    save_signals(tmp_path, (signal, replace(signal, name="C_P02")), "fixture")
    result = forecast_diagnostics(inputs, features, tmp_path, "fixture")
    coverage = result[result.metric.eq("quantile_coverage")]
    assert len(coverage) == 10
    np.testing.assert_array_equal(coverage.value.to_numpy(dtype=float), np.ones(10))
    assert result[result.metric.eq("pinball")].value.eq(0).all()
