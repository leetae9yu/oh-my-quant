import numpy as np
import pytest

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.models.factors import FactorModel, HMM
from omq.models.synthetic_market import asset_returns, build_market


def _model() -> FactorModel:
    eye = np.eye(6)
    hmm = HMM(np.ones(1), np.ones((1, 1)), np.zeros((1, 6)), eye[None], 0.0)
    return FactorModel(
        np.zeros((10, 6)), np.zeros(2, dtype=np.int64), hmm, np.array([5.0]),
        np.zeros(2), np.zeros(2), np.zeros(2, dtype=np.int64), np.eye(2),
    )


def test_flat_factors_leave_only_carry_and_fees() -> None:
    # Given: two years of zero factor moves at 4% bills and 5% long yields.
    factors = np.zeros((504, 6))

    returns, levels = asset_returns(_model(), factors, np.array([0.04, 0.05]))

    # Then: annual log growth is SPY 0, BIL carry, QLD -(financing + fee), TLT coupon.
    growth = {t: float(np.log1p(r[1:]).sum() / 2) for t, r in returns.items()}
    assert growth["SPY"] == pytest.approx(0.0)
    assert growth["BIL"] == pytest.approx(0.04 - 0.00135, abs=5e-4)
    assert growth["QLD"] == pytest.approx(-(0.04 + 0.005552) - 0.0095, abs=5e-4)
    assert growth["TLT"] == pytest.approx(0.05 - 0.0015, abs=2e-3)
    assert levels[-1] == pytest.approx([0.04, 0.05])


def test_synthetic_market_runs_through_the_dca_engine() -> None:
    # Given: SPY rising 10% a year with KRW flat, over three years.
    factors = np.zeros((756, 6))
    factors[:, 0] = np.log(1.10) / 252
    market = build_market(_model(), factors, np.array([0.03, 0.04]), 1300.0, "2030-01-01")

    # When: a KRW DCA with taxes and costs, liquidated after two years.
    result = run_portfolio_dca(market, PortfolioPlan(
        {"SPY": 1.0}, "2030-02-01", "2031-12-01",
        transaction_cost=0.001, fx_spread=0.001,
    ))

    # Then: dividends are paid and taxed; XIRR lands near the 10% total return,
    # and only withholding and trading costs dent the otherwise rising path.
    assert result.gross_dividends_krw > 0
    assert 0.07 < result.xirr < 0.10
    assert -0.01 < result.mdd <= 0
