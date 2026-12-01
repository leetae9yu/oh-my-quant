import numpy as np
import pytest

from omq.models.structural import (
    bill_return, bond_fund_return, fit_growth_spread, leveraged_return, par_bond_price,
)


def test_par_bond_prices_at_one_when_coupon_equals_yield() -> None:
    price = par_bond_price(np.array([0.05]), np.array([0.05]), 20.0)

    assert price[0] == pytest.approx(1.0)


def test_zero_yield_prices_at_face_plus_undiscounted_coupons() -> None:
    price = par_bond_price(np.array([0.02, 0.0]), np.array([0.0, 0.0]), 25.0)

    assert price == pytest.approx([1.5, 1.0])


def test_bond_fund_loses_about_duration_times_yield_rise() -> None:
    # Given: a 25-year fund at 4%; yields jump 10bp overnight (dt ~ 0).
    yields = np.array([0.04, 0.041])
    dt = np.array([np.nan, 1e-9])

    # When
    change = bond_fund_return(yields, dt, fee=0.0, maturity=25.0)[1]

    # Then: modified duration of a 25y 4% par bond is ~15.7 years.
    assert change == pytest.approx(-0.0157, abs=0.0005)


def test_bill_accrues_prior_yield_net_of_fee() -> None:
    out = bill_return(np.array([0.05, 0.0]), np.array([np.nan, 0.5]), fee=0.01)

    assert np.isnan(out[0])
    assert out[1] == pytest.approx(0.02)


def test_leveraged_fund_pays_financing_on_borrowed_exposure() -> None:
    # Given: flat underlying for one year at a 5% short rate, 1% spread, 1% fee.
    underlying = np.array([np.nan, 0.0])
    rates = np.array([0.05, 0.05])
    dt = np.array([np.nan, 1.0])

    out = leveraged_return(underlying, rates, dt, leverage=2.0, fee=0.01, spread=0.01)

    # Then: (2-1) * (5% + 1%) + 1% = 7% drag.
    assert out[1] == pytest.approx(-0.07)


def test_growth_spread_recovers_the_true_financing_spread() -> None:
    rng = np.random.default_rng(0)
    underlying = np.r_[np.nan, rng.normal(0.0004, 0.01, 2000)]
    rates = np.full(2001, 0.02)
    dt = np.r_[np.nan, np.full(2000, 1 / 252)]
    actual = leveraged_return(underlying, rates, dt, 2.0, 0.0095, 0.004)

    spread = fit_growth_spread(actual, underlying, rates, dt, 2.0, 0.0095)

    assert spread == pytest.approx(0.004, abs=1e-4)
