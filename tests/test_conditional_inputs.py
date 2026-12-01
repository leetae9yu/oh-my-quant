from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.research import conditional_inputs
from omq.research.conditional_inputs import LearningDaily, TICKERS, holding_panel


def _daily_fixture() -> LearningDaily:
    closes = kst_closes(pd.bdate_range("1999-12-01", "2000-04-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=list(TICKERS))
    return LearningDaily(returns, pd.DataFrame("fixture", index=closes, columns=list(TICKERS)))


def test_holding_label_excludes_entry_return_and_includes_exit_return() -> None:
    # Given: known entry/exit times and three distinct returns.
    daily = _daily_fixture()
    initial = holding_panel(daily)
    row = list(map(str, initial.returns.index)).index("2000-01")
    entry, end = initial.execution[row], initial.label_end[row]
    daily.returns.loc[entry, "QQQ"] = 0.5
    next_close = daily.returns.index[int(daily.returns.index.searchsorted(entry)) + 1]
    daily.returns.loc[next_close, "QQQ"] = 0.1
    daily.returns.loc[end, "QQQ"] = 0.2
    # When
    panel = holding_panel(daily)
    # Then: the return earned before buying at entry is not included.
    assert panel.returns["QQQ"].iloc[row] == pytest.approx(0.32)


def test_previous_holding_label_is_not_mature_at_next_funding() -> None:
    # Given
    panel = holding_panel(_daily_fixture())
    months = list(map(str, panel.returns.index))
    jan, feb, mar = (months.index(month) for month in ("2000-01", "2000-02", "2000-03"))
    # When
    maturity = panel.label_end[jan]
    # Then: next execution is after February funding, so learning waits.
    assert maturity > panel.funding[feb]
    assert maturity < panel.funding[mar]
    assert pd.isna(panel.label_end[-1])
    assert panel.returns.iloc[-1].isna().all()


def test_qld_actual_returns_override_only_observed_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: actual QLD appears after several hypothetical learning days.
    days = pd.bdate_range("2006-06-16", "2006-06-30")
    daily = pd.DataFrame({
        "market": np.log1p(0.005), "nasdaq": np.log1p(0.01),
        "bill": 0.05, "ten": 0.06, "gold": 500.0,
    }, index=days)
    raw = pd.DataFrame({
        "permno": [86755], "date": [pd.Timestamp("2006-06-21")], "ret": [0.02],
    })
    qld = pd.DataFrame({"date": [pd.Timestamp("2006-06-21")], "ret": [0.04]})
    files = {"crsp_etf_daily.parquet": raw, "crsp_qld_daily.parquet": qld}
    def fixture_parquet(path: Path) -> pd.DataFrame:
        return files[path.name]

    monkeypatch.setattr(conditional_inputs, "daily_inputs", lambda: daily)
    monkeypatch.setattr(pd, "read_parquet", fixture_parquet)
    # When
    result = conditional_inputs.learning_daily()
    # Then: no full-sample calibrated spread or actual return leaks backward.
    before, actual = kst_closes(pd.DatetimeIndex(["2006-06-20", "2006-06-21"]))
    assert result.returns.loc[before, "QLD"] == pytest.approx(0.02 - 0.0695 / 365.25)
    assert result.sources.loc[before, "QLD"] == "qld_structural_hypothetical"
    assert result.returns.loc[actual, "QLD"] == pytest.approx(0.04)
    assert result.sources.loc[actual, "QLD"] == "actual_etf"
