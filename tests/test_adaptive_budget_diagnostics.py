import gzip
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omq.research.adaptive_budget_diagnostics import (
    _budget_rows,
    _decision_positions,
)
from omq.research.adaptive_budget_math import (
    RiskDiagnosticError, budget_ratio, fixed_allocation_path_risk,
    fractional_worst, normalized_basket_covariance, p20_risk,
    security_loss, wealth_floor,
)
from omq.research.adaptive_types import ASSETS, PreparedSignals
from tests.test_adaptive_allocation import synthetic_bundle


def test_fractional_worst_uses_partial_boundary_mass() -> None:
    # Given
    losses = np.array([1., 2., 3., 4.])
    # When
    result = fractional_worst(losses, .375)
    # Then: worst mass is one full 4 plus half of 3.
    assert result == pytest.approx((4 + .5 * 3) / 1.5)


def test_fixed_allocation_paths_include_initial_wealth_one() -> None:
    # Given: every block falls 20% first, then recovers, so omitting V0 hides the loss.
    block = np.zeros(21)
    block[0], block[1] = -.2, .25
    history = np.tile(block, 36)[:, None]
    # When
    result = fixed_allocation_path_risk(history, np.ones(1))
    # Then
    assert result == pytest.approx(.2)


def test_realized_usd_cash_adds_causal_fx_path_risk() -> None:
    # Given: half KRW cash and half USD cash; FX falls 20% then recovers per block.
    bundle = synthetic_bundle(756)
    spy = ASSETS.index("SPY")
    block = np.zeros(21)
    block[0], block[1] = -.2, .25
    bundle.learning_usd[:, spy] = 0
    bundle.learning_krw[:, spy] = np.tile(block, 36)
    securities = np.zeros(len(ASSETS))
    # When
    result = p20_risk(bundle, 755, securities, .5, .5)
    # Then: total wealth falls from 1 to .9 before recovering.
    assert result == pytest.approx(.1)


def test_zero_usd_cash_never_multiplies_missing_fx() -> None:
    # Given
    bundle = synthetic_bundle(756)
    spy = ASSETS.index("SPY")
    bundle.learning_usd[:, spy] = np.nan
    bundle.learning_krw[:, spy] = np.nan
    # When
    result = p20_risk(bundle, 755, np.zeros(len(ASSETS)), 1, 0)
    # Then
    assert result == 0


def test_decision_alignment_is_strict_on_both_sides() -> None:
    # Given
    closes = pd.date_range("2020-01-01", periods=3, tz="Asia/Seoul")
    # When
    origin, subsequent = _decision_positions(closes, closes[1])
    # Then
    assert origin == 0
    assert subsequent == 2


def test_p14_target_and_post_fill_losses_remain_separate() -> None:
    # Given
    lower = np.array([-.04, -.02, np.nan])
    target = np.array([.25, 0, 0])
    post_fill = np.array([.75, 0, 0])
    # When
    target_loss = security_loss(target, lower)
    post_fill_loss = security_loss(post_fill, lower)
    # Then
    assert target_loss == pytest.approx(.01)
    assert post_fill_loss == pytest.approx(.03)


def test_p14_ignores_missing_bounds_only_for_zero_weight_sleeves() -> None:
    # Given
    lower = np.array([-.04, np.nan])
    # When / Then
    assert security_loss(np.array([.5, 0]), lower) == pytest.approx(.02)
    assert security_loss(np.array([.5, .1]), lower) is None


def test_zero_nominal_budget_distinguishes_obedience_from_breach() -> None:
    # Given / When / Then
    assert budget_ratio(0, 0) == 0
    assert np.isinf(budget_ratio(.01, 0))


def test_normalized_hedge_basket_omits_unheld_missing_assets() -> None:
    # Given
    weights = np.array([.10, .30, 0, 0])
    covariance = np.array([-.02, .01, np.nan, np.nan])
    # When
    result = normalized_basket_covariance(weights, covariance)
    # Then
    assert result == pytest.approx(.25 * -.02 + .75 * .01)


def test_floor_path_uses_funding_neutral_twr_and_initial_wealth() -> None:
    # Given: a 100 deposit raises NAV from 100 to 190 but unitized wealth falls 10%.
    nav = np.array([100., 190., 190. / .9])
    external_flow = np.array([100., 0.])
    returns = (nav[1:] - external_flow) / nav[:-1] - 1
    # When
    breaches, lowest, ratio = wealth_floor(returns)
    # Then
    assert breaches == 0
    assert lowest == pytest.approx(.9)
    np.testing.assert_allclose(ratio, [1, .9, 1])


def test_diagnostic_error_preserves_original_failure_in_context_manager() -> None:
    @contextmanager
    def scope() -> Generator[None, None, None]:
        yield

    with pytest.raises(RiskDiagnosticError, match="forecast mismatch"):
        with scope():
            raise RiskDiagnosticError("forecast mismatch")


def test_budget_artifact_roundtrip_uses_known_bound_and_first_fill(tmp_path: Path) -> None:
    inputs = synthetic_bundle(3)
    dates = inputs.native.closes
    decision_at = dates[0] + pd.Timedelta(hours=3)
    cohort = dates[0].strftime("%Y-%m")
    (tmp_path / "P14_W").mkdir()
    prefix = tmp_path / "P14_W" / f"{cohort}__2025-12__taxed"
    qqq = ASSETS.index("QQQ")
    target = np.zeros(len(ASSETS) + 1)
    target[qqq], target[-1] = .25, .75
    with gzip.open(prefix.with_suffix(".policy.jsonl.gz"), "wt") as stream:
        _ = stream.write(json.dumps({
            "at_kst": str(decision_at), "ready": True, "final": target.tolist(),
            "wealth": 1., "peak": 1.,
        }) + "\n")
    weights = pd.DataFrame(0., index=dates, columns=ASSETS)
    weights["QQQ"] = [.1, .75, .1]
    weights.to_parquet(prefix.with_suffix(".weights.parquet"))
    pd.DataFrame({
        "krw_weight": [.65, 0., .65], "usd_weight": .1,
        "receivable_weight": .1, "pending_sales_weight": .05,
    }, index=dates).to_parquet(prefix.with_suffix(".cash.parquet"))
    pd.Series([0., 0.], index=dates[1:]).to_csv(prefix.with_suffix(".returns.csv"))
    lower = np.full((3, len(ASSETS)), np.nan)
    lower[:, qqq] = [-.04, -.8, -.8]
    ready = np.ones(3, dtype=np.bool_)
    signal = PreparedSignals(
        "P14", np.tile(target, (3, 1)), ready, ready, {"lower_bound": lower},
    )
    records = pd.DataFrame([{"policy": "P14_W", "first": cohort, "last": "2025-12"}])
    result = pd.DataFrame(_budget_rows(inputs, tmp_path, records, {"P14": (signal, signal)}))
    losses = result[result.measure.eq("weighted_marginal_security_loss_ratio")].set_index("exposure_state")
    assert losses.loc["final_target", "mean_budget_ratio"] == pytest.approx(.5)
    assert losses.loc["post_fill", "mean_budget_ratio"] == pytest.approx(1.5)
    assert losses.violations.tolist() == [0, 1]
    fx = result[result.measure.eq("usd_fx_exposed_cash_weight")]
    assert fx.mean_value.iloc[0] == pytest.approx(.25)
