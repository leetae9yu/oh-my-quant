from pathlib import Path

import numpy as np
import pandas as pd  # noqa: PANDAS_OK

from omq.research.conditional_inputs import HoldingPanel
from omq.research.conditional_moments import HistoryWindow
from omq.research.currency_risk import (
    CommonCurrencyHistory,
    CurrencyPanels,
    FxAlignment,
    common_matured_history,
)
from omq.research.risk_program_inputs import (
    ASSETS,
    RiskProgramInputCache,
    build_input_record,
    calibrate_static_gates,
)
from scripts.prepare_risk_program_allocations import write_input_cache

ALL_ASSETS = [*ASSETS, "QLD"]


def _alignment(
    levels: np.ndarray,
    dates: pd.DatetimeIndex,
) -> FxAlignment:
    source = pd.Series(
        dates.tz_localize(None) - pd.Timedelta(days=1),
        index=dates,
    )
    return FxAlignment(
        pd.Series(levels, index=dates),
        source,
        pd.Series(1.0, index=dates),
    )


def _panels(rows: int = 122) -> CurrencyPanels:
    months = pd.period_range("1989-01", periods=rows, freq="M")
    funding = pd.date_range(
        "1989-01-02 09:00", periods=rows, freq="MS", tz="Asia/Seoul"
    )
    execution = funding + pd.Timedelta(days=2, hours=20)
    label_end = execution + pd.offsets.MonthBegin(1)
    angle = np.arange(rows, dtype=float)
    usd_values = np.column_stack((
        0.012 + 0.04 * np.sin(angle),
        0.015 + 0.05 * np.cos(angle * 0.7),
        0.006 + 0.03 * np.sin(angle * 1.3),
        np.full(rows, 0.002),
        np.full(rows, 9.0),
    ))
    fx = 0.005 * np.sin(angle * 0.3)
    krw_values = (1 + usd_values) * (1 + fx[:, None]) - 1
    usd = HoldingPanel(
        funding,
        execution,
        label_end,
        pd.DataFrame(usd_values, index=months, columns=ALL_ASSETS),
    )
    krw = HoldingPanel(
        funding,
        execution,
        label_end,
        pd.DataFrame(krw_values, index=months, columns=ALL_ASSETS),
    )
    starts = np.full(rows, 1_000.0)
    return CurrencyPanels(
        usd,
        krw,
        _alignment(starts, execution),
        _alignment(starts * (1 + fx), label_end),
    )


def test_shared_record_is_four_asset_causal_and_exactly_moment_matched() -> None:
    # Given: 120 matured labels plus two labels unavailable at funding.
    panels = _panels()
    funding = panels.usd.label_end[-2]
    history = common_matured_history(panels, funding, observations=120)

    # When
    record = build_input_record(history)

    # Then
    assert record.historical_usd120x4.shape == (120, 4)
    assert record.historical_fx120.shape == (120,)
    assert record.label_end_cutoff < record.funding
    assert max(pd.Timestamp(value) for value in record.historical_label_ends) < funding
    assert np.max(record.historical_usd120x4[:, 3]) < 1
    np.testing.assert_allclose(
        record.scenarios_usd_empirical.mean(axis=0),
        record.mean_usd,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        np.cov(record.scenarios_usd_gaussian, rowvar=False, ddof=1),
        record.cov_usd,
        atol=1e-11,
    )
    assert record.historical_fx_end_quotes[-1] < record.label_end_cutoff.isoformat()


def test_future_labels_cannot_change_shared_record() -> None:
    # Given
    panels = _panels()
    funding = panels.usd.label_end[-2]
    original = build_input_record(
        common_matured_history(panels, funding, observations=120)
    )
    panels.usd.returns.iloc[-2:] = 999.0
    panels.krw.returns.iloc[-2:] = 999.0

    # When
    mutated = build_input_record(
        common_matured_history(panels, funding, observations=120)
    )

    # Then
    np.testing.assert_array_equal(
        original.historical_usd120x4,
        mutated.historical_usd120x4,
    )
    np.testing.assert_array_equal(original.mean_usd, mutated.mean_usd)
    np.testing.assert_array_equal(original.cov_usd, mutated.cov_usd)


def test_static_gate_calibration_ignores_post_1999_returns() -> None:
    # Given
    panels = _panels()
    original = calibrate_static_gates(panels.usd)
    post_calibration = panels.usd.returns.index >= pd.Period("2000-01", freq="M")
    panels.usd.returns.loc[post_calibration, list(ASSETS)] = -0.99

    # When
    mutated = calibrate_static_gates(panels.usd)

    # Then
    np.testing.assert_array_equal(original, mutated)


def test_npz_cache_is_pickle_free_and_uses_documented_shapes(tmp_path: Path) -> None:
    # Given
    record = build_input_record(
        common_matured_history(
            _panels(),
            _panels().usd.label_end[-2],
            observations=120,
        )
    )
    cache = RiskProgramInputCache(ASSETS, np.array([0.4, 0.5, 0.6]), (record,))

    # When
    write_input_cache(cache, tmp_path)

    # Then
    with np.load(tmp_path / "allocation_inputs.npz", allow_pickle=False) as saved:
        assert saved["assets"].tolist() == list(ASSETS)
        assert saved["historical_usd120x4"].shape == (1, 120, 4)
        assert saved["cov_usd"].shape == (1, 4, 4)
        assert saved["historical_fx120"].shape == (1, 120)
