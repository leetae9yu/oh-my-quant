import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import pytest

from omq.research.conditional_inputs import HoldingPanel
from omq.research.conditional_moments import (
    conditional_moments,
    matured_window,
    unconditional_moments,
)
from omq.research.currency_risk import (
    CurrencyPanels,
    FxAlignment,
    common_matured_history,
    currency_panels,
    estimate_currency_risk,
    forecast_risk,
)
from omq.strategies.conditional_allocator import ASSETS

TICKERS = ["SPY", "QQQ", "GLD", "BIL", "QLD"]


def _holding_panel(returns: np.ndarray) -> HoldingPanel:
    rows = len(returns)
    execution = pd.date_range(
        "2020-01-04 06:00", periods=rows, freq="MS", tz="Asia/Seoul"
    )
    label_end = execution + pd.offsets.MonthBegin(1)
    months = pd.period_range("2020-01", periods=rows, freq="M")
    return HoldingPanel(
        execution - pd.Timedelta(days=2),
        execution,
        label_end,
        pd.DataFrame(returns, index=months, columns=TICKERS),
    )


def _alignment(
    levels: list[float],
    closes: pd.DatetimeIndex,
) -> FxAlignment:
    sources = pd.Series(
        closes.tz_localize(None).normalize() - pd.Timedelta(days=1),
        index=closes,
    )
    return FxAlignment(
        pd.Series(levels, index=closes),
        sources,
        pd.Series(1.0, index=closes),
    )


def test_currency_labels_use_exact_multiplication_and_preceding_quotes() -> None:
    # Given: same-date quotes disagree sharply with preceding observable quotes.
    usd = np.array([
        [0.10, 0.10, 0.10, 0.10, 0.10],
        [0.00, 0.00, 0.00, 0.00, 0.00],
    ])
    panel = _holding_panel(usd)
    start_day = panel.execution[0].tz_convert("America/New_York").date()
    end_day = panel.label_end[0].tz_convert("America/New_York").date()
    raw_fx = pd.DataFrame([
        (pd.Timestamp(start_day) - pd.Timedelta(days=1), "KRW", "AR", 1_000.0),
        (pd.Timestamp(start_day) - pd.Timedelta(days=1), "USD", "AR", 1.0),
        (pd.Timestamp(start_day), "KRW", "AR", 2_000.0),
        (pd.Timestamp(start_day), "USD", "AR", 1.0),
        (pd.Timestamp(end_day) - pd.Timedelta(days=1), "KRW", "AR", 1_100.0),
        (pd.Timestamp(end_day) - pd.Timedelta(days=1), "USD", "AR", 1.0),
        (pd.Timestamp(end_day), "KRW", "AR", 3_000.0),
        (pd.Timestamp(end_day), "USD", "AR", 1.0),
    ], columns=["date", "tocurd", "exrattpd", "exratd"])

    # When
    converted = currency_panels(panel, raw_fx)

    # Then: 1.10 USD growth times 1.10 FX growth is exactly 1.21 KRW growth.
    assert converted.krw.returns.iloc[0, 0] == pytest.approx(0.21)
    assert converted.start_fx.source_dates.iloc[0] == pd.Timestamp(start_day) - pd.Timedelta(days=1)
    assert converted.end_fx.source_dates.iloc[0] == pd.Timestamp(end_day) - pd.Timedelta(days=1)


def test_common_history_uses_same_mask_and_strictly_matured_labels() -> None:
    # Given: one KRW label is missing and the final label ends at funding.
    values = np.arange(30, dtype=float).reshape(6, 5) / 100
    usd = _holding_panel(values)
    krw_returns = usd.returns.copy()
    krw_returns.iloc[2, 1] = np.nan
    funding = usd.label_end[5]
    start_fx = _alignment([1_000.0] * 6, usd.execution)
    end_fx = _alignment([1_010.0] * 6, usd.label_end)
    panels = CurrencyPanels(
        usd,
        HoldingPanel(usd.funding, usd.execution, usd.label_end, krw_returns),
        start_fx,
        end_fx,
    )

    # When
    history = common_matured_history(panels, funding, observations=3)

    # Then
    expected = [usd.returns.index[1], usd.returns.index[3], usd.returns.index[4]]
    assert history.usd.returns.index.tolist() == expected
    assert history.krw.returns.index.tolist() == expected
    assert history.label_end.max() < funding
    assert np.isfinite(history.usd.returns.to_numpy()).all()
    assert np.isfinite(history.krw.returns.to_numpy()).all()


def test_k0_k1_share_usd_mean_but_use_currency_specific_caps_and_risk() -> None:
    # Given: USD BIL is constant while KRW BIL carries a varying common FX return.
    usd_values = np.array([
        [-0.08, -0.10, 0.02, 0.001, -0.20],
        [0.03, 0.05, -0.01, 0.001, 0.10],
        [0.07, 0.09, 0.03, 0.001, 0.18],
        [-0.02, -0.03, 0.01, 0.001, -0.06],
    ])
    fx_returns = np.array([0.04, -0.03, 0.02, -0.01])
    usd = _holding_panel(usd_values)
    krw_values = (1 + usd_values) * (1 + fx_returns[:, None]) - 1
    krw = HoldingPanel(
        usd.funding,
        usd.execution,
        usd.label_end,
        pd.DataFrame(krw_values, index=usd.returns.index, columns=TICKERS),
    )
    panels = CurrencyPanels(
        usd,
        krw,
        _alignment([1_000.0] * 4, usd.execution),
        _alignment([1_040.0, 970.0, 1_020.0, 990.0], usd.label_end),
    )
    history = common_matured_history(
        panels, usd.label_end[-1] + pd.Timedelta(days=1), observations=4
    )

    # When
    estimate = estimate_currency_risk(history)
    probabilities = pd.DataFrame(
        0.25, index=usd.returns.index, columns=range(4)
    )
    b2_history = matured_window(
        usd, probabilities, history.funding, observations=4
    )
    baseline = unconditional_moments(b2_history.returns)
    b2_usd = conditional_moments(
        b2_history, np.full(4, 0.25), baseline
    ).mixture

    # Then
    np.testing.assert_array_equal(estimate.mean_usd, b2_usd.mean)
    np.testing.assert_array_equal(estimate.covariance_usd, b2_usd.covariance)
    assert estimate.risk_cap_usd == pytest.approx(
        0.9 * np.std(usd_values[:, 0], ddof=1)
    )
    assert estimate.risk_cap_krw == pytest.approx(
        0.9 * np.std(krw_values[:, 0], ddof=1)
    )
    bil = np.zeros(len(ASSETS))
    bil[ASSETS.index("BIL")] = 1.0
    assert forecast_risk(bil, estimate.covariance_usd[np.ix_(
        [TICKERS.index(asset) for asset in ASSETS],
        [TICKERS.index(asset) for asset in ASSETS],
    )]) == pytest.approx(0.0)
    assert forecast_risk(bil, estimate.covariance_krw[np.ix_(
        [TICKERS.index(asset) for asset in ASSETS],
        [TICKERS.index(asset) for asset in ASSETS],
    )]) > 0.0
