import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.volume_pressure import monthly_volume_pressure


def test_volume_warning_uses_only_completed_closes_before_kst_funding() -> None:
    # Given: a future February buy-day selloff and high dollar volume.
    closes = kst_closes(pd.bdate_range("1999-04-01", "2000-05-10"))
    returns = pd.Series(0.0, index=closes)
    volume = pd.Series(100.0, index=closes)
    buy = kst_closes(pd.DatetimeIndex(["2000-02-01"]))[0]
    altered_returns = returns.copy()
    altered_volume = volume.copy()
    altered_returns.loc[buy:buy] = -0.2
    altered_volume.loc[buy:buy] = 10_000.0

    # When: the same February funding is evaluated under the later shock.
    baseline = monthly_volume_pressure(returns, volume, "2000-02-01", "2000-02-01")
    changed = monthly_volume_pressure(
        altered_returns, altered_volume, "2000-02-01", "2000-02-01"
    )

    # Then: the warning is unchanged, although the future drawdown label differs.
    assert changed["2000-02"].concentration == baseline["2000-02"].concentration
    assert changed["2000-02"].burst == baseline["2000-02"].burst
    assert changed["2000-02"].loss_event is True
    assert baseline["2000-02"].loss_event is False


def test_vendor_low_volume_outlier_invalidates_only_affected_signal_months() -> None:
    # Given: one impossible 0.05%-of-normal observation in prior known sessions.
    closes = kst_closes(pd.bdate_range("2006-11-01", "2007-07-10"))
    returns = pd.Series(0.0, index=closes)
    volume = pd.Series(100.0, index=closes)
    outlier = kst_closes(pd.DatetimeIndex(["2007-03-01"]))[0]
    volume.loc[outlier:outlier] = 0.05

    # When: March and July monthly signals are read after the anomaly.
    result = monthly_volume_pressure(
        returns, volume, "2007-03-01", "2007-07-01"
    )

    # Then: the affected next funding is unscored, not manufactured by imputation.
    assert result["2007-03"].concentration is False
    assert result["2007-04"].concentration is None
    assert result["2007-04"].burst is None
    assert result["2007-07"].concentration is False


def test_volume_warning_requires_identical_observed_return_sessions() -> None:
    closes = kst_closes(pd.bdate_range("1999-04-01", "2000-01-10"))
    returns = pd.Series(0.0, index=closes)
    volume = pd.Series(100.0, index=closes[:-1])

    with pytest.raises(ValueError, match="identical unique sessions"):
        monthly_volume_pressure(returns, volume, "2000-01-01", "2000-01-01")
