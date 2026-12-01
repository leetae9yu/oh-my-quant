import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.strategies.sector_vol_budget import sector_volatility_weights


def test_monthly_krw_volatility_budget_cannot_see_buy_day_shock() -> None:
    closes = kst_closes(pd.bdate_range("2024-01-02", "2025-03-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["XLK", "XLV"])
    fx = pd.Series(1000.0, index=closes)
    buy = kst_closes(pd.DatetimeIndex(["2025-02-03"]))[0]
    returns.loc[buy, "XLK"] = 0.5

    actual = sector_volatility_weights(returns, fx, "2025-02-01", "2025-03-01")
    no_shock = returns.copy()
    no_shock.loc[buy, "XLK"] = 0.0
    counterfactual = sector_volatility_weights(
        no_shock, fx, "2025-02-01", "2025-03-01"
    )

    assert actual["2025-02"] == counterfactual["2025-02"]
    assert actual["2025-03"]["XLK"] < counterfactual["2025-03"]["XLK"]
    assert sum(actual["2025-03"].values()) == pytest.approx(1)


def test_exchange_rate_changes_affect_pre_funding_krw_risk() -> None:
    closes = kst_closes(pd.bdate_range("2024-01-02", "2025-02-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["XLK", "XLV"])
    fx = pd.Series(1000.0, index=closes)
    fx.iloc[-50:-1:2] = 1030.0
    constant = sector_volatility_weights(
        returns, pd.Series(1000.0, index=closes), "2025-02-01", "2025-02-01"
    )
    variable = sector_volatility_weights(returns, fx, "2025-02-01", "2025-02-01")

    assert constant["2025-02"]["XLK"] == 1
    assert variable["2025-02"]["XLK"] < 1


def test_volatility_budget_defaults_to_xlv_without_history() -> None:
    closes = kst_closes(pd.bdate_range("1999-12-01", "2000-01-10"))
    returns = pd.DataFrame(0.0, index=closes, columns=["XLK", "XLV"])
    fx = pd.Series(1000.0, index=closes)

    assert sector_volatility_weights(
        returns, fx, "2000-01-01", "2000-01-01"
    ) == {"2000-01": {"XLK": 0.0, "XLV": 1.0}}
