import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.conditional_allocator import ASSETS
from scripts.diagnose_next_exposure import rebound_diagnostics
from scripts.diagnose_next_risk import holding_realization


def test_holding_realization_excludes_entry_return_and_preserves_buy_hold_drift() -> None:
    # Given: the entry price jump must be excluded; the next two days are +10%, -10%.
    closes = kst_closes(pd.bdate_range("2025-01-02", periods=3))
    daily = pd.DataFrame(0.0, index=closes, columns=list(ASSETS))
    daily["QQQ"] = [9.0, 0.1, -0.1]
    weights = np.array([0.5 if name in ("QQQ", "BIL") else 0 for name in ASSETS])
    # When
    total, rv = holding_realization(daily, (closes[0], closes[-1]), weights)
    # Then: buy-and-hold NAV 1 -> 1.05 -> .995, not constant-mix 1.05*.95.
    assert total == pytest.approx(-0.005)
    assert rv == pytest.approx(0.05**2 + (0.995 / 1.05 - 1)**2)


def test_rebound_delay_uses_us_month_and_marks_unreached_threshold() -> None:
    # Given: February rebounds; April rebounds but never reaches 0.8 exposure.
    dates = kst_closes(pd.DatetimeIndex(["2025-02-03", "2025-02-04", "2025-04-01"]))
    exposure = pd.Series([0.5, 0.9, 0.6], index=dates)
    market = pd.Series([-0.1, 0.1, -0.1, 0.1], index=pd.period_range("2025-01", periods=4, freq="M"))
    # When
    result = rebound_diagnostics(exposure, market)
    # Then
    assert result.sessions_to_0_8.tolist() == [1, -1]
    assert result.reached_0_8.tolist() == [True, False]
