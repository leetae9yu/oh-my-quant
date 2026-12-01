from dataclasses import replace

import pandas as pd
import pytest

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioPlan, make_market, run_portfolio_dca

CLOSES = kst_closes(pd.bdate_range("2025-01-27", "2025-03-10"))
FX = pd.Series(1000.0, index=CLOSES)


def _frame(**moves: dict[str, float]) -> pd.DataFrame:
    frame = pd.DataFrame(0.0, index=CLOSES, columns=list(moves))
    for ticker, by_day in moves.items():
        for us_day, value in by_day.items():
            frame.loc[kst_closes(pd.DatetimeIndex([us_day]))[0], ticker] = value
    return frame


def _plan(**kwargs: object) -> PortfolioPlan:
    base: dict[str, object] = {
        "weights": {"A": 0.5, "B": 0.5}, "first_month": "2025-02-01",
        "last_month": "2025-03-01", "monthly_krw": 1_000_000,
        "annual_gain_exemption_krw": 0,
    }
    return PortfolioPlan(**(base | kwargs))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("rebalance", "weight_a"), [("buy_underweight", 0.5), ("pro_rata", 0.6)]
)
def test_new_money_fills_the_underweight_etf(rebalance: str, weight_a: float) -> None:
    # Given: A doubles after the February buy; March brings $1,000 of new money.
    returns = _frame(A={"2025-02-10": 1.0}, B={})
    market = make_market(returns, returns, FX, {})

    # When
    result = run_portfolio_dca(market, _plan(rebalance=rebalance))

    # Then: buy-only rebalancing restores 50/50 (A $1,250, B $1,250); pro rata drifts.
    assert result.final_weights["A"] == pytest.approx(weight_a)


def test_sellable_restriction_keeps_unlisted_assets_unsold() -> None:
    # Given: A doubles after a 50/50 buy; March targets 100% B with full selling.
    returns = _frame(A={"2025-02-10": 1.0}, B={})
    market = make_market(returns, returns, FX, {})
    targets = {"2025-02": {"A": 0.5, "B": 0.5}, "2025-03": {"B": 1.0}}

    # When: only B may be sold.
    result = run_portfolio_dca(market, _plan(
        rebalance="sell_rebalance", monthly_weights=targets, sellable=("B",),
    ))

    # Then: no interim sale happens, so A's $1,000 stays and B holds $1,500.
    assert result.rebalance_sale_proceeds_krw == 0
    assert result.final_weights["A"] == pytest.approx(0.4)


def test_december_harvest_resets_basis_within_the_exemption() -> None:
    # Given: A doubles in November 2025, before the December funding close;
    # the sale settles in 2025, the final 2026 sale gets a fresh exemption.
    closes = kst_closes(pd.bdate_range("2025-10-27", "2026-01-16"))
    returns = pd.DataFrame(0.0, index=closes, columns=["A"])
    returns.loc[kst_closes(pd.DatetimeIndex(["2025-11-10"]))[0], "A"] = 1.0
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    plan = PortfolioPlan(
        {"A": 1.0}, "2025-11-01", "2026-01-01", monthly_krw=1_000_000,
        annual_gain_exemption_krw=600_000,
    )

    # When
    plain = run_portfolio_dca(market, plan)
    harvested = run_portfolio_dca(market, replace(plan, harvest_exemption=True))

    # Then: 1.0m gain; harvest realizes 600k tax-free in 2025, leaving 400k
    # for 2026 (below its exemption), versus 400k taxable without harvesting.
    assert harvested.realized_gain_by_year_krw[2025] == pytest.approx(600_000)
    assert harvested.capital_gains_tax_krw == pytest.approx(0)
    assert plain.capital_gains_tax_krw == pytest.approx(0.22 * 400_000)
    assert harvested.terminal_krw - plain.terminal_krw == pytest.approx(88_000)


def test_capital_gains_are_netted_across_etfs_before_tax() -> None:
    # Given: one $1,000 purchase split 50/50, then A +50% and B -30%.
    returns = _frame(A={"2025-02-10": 0.5}, B={"2025-02-10": -0.3})
    market = make_market(returns, returns, FX, {})

    # When
    result = run_portfolio_dca(market, _plan(last_month="2025-02-01"))

    # Then: 1.1m KRW proceeds - 1.0m basis = 100k gain, taxed at 22% once.
    assert result.capital_gain_krw == pytest.approx(100_000)
    assert result.capital_gains_tax_krw == pytest.approx(22_000)
    assert result.terminal_krw == pytest.approx(1_078_000)


def test_ex_date_price_drop_is_offset_by_the_dividend_receivable() -> None:
    # Given: a 10% distribution; price drops 10% on the ex-date, paid four days later.
    total = _frame(A={})
    price = _frame(A={"2025-02-10": -0.1})
    pays = {"A": pd.DataFrame({"ex_date": ["2025-02-10"], "pay_date": ["2025-02-14"]})}
    market = make_market(price, total, FX, pays)

    # When: no US or Korean tax at all.
    result = run_portfolio_dca(market, _plan(
        weights={"A": 1.0}, last_month="2025-02-01", us_dividend_withholding=0.0,
        capital_gains_rate=0.0, korean_dividend_tax=False,
    ))

    # Then: the time-weighted return never dips and the dividend is reinvested.
    assert result.mdd == 0
    assert result.gross_dividends_krw == pytest.approx(100_000)
    assert result.terminal_krw == pytest.approx(1_000_000)


def test_mean_annual_mdd_resets_at_us_calendar_year_boundary() -> None:
    # Given: the asset falls 20% in December, then another 40% on January's first session.
    closes = kst_closes(pd.bdate_range("2024-11-25", "2025-01-31"))
    returns = pd.DataFrame(0.0, index=closes, columns=["A"])
    for us_day, loss in [("2024-12-16", -0.2), ("2025-01-02", -0.4)]:
        returns.loc[kst_closes(pd.DatetimeIndex([us_day]))[0], "A"] = loss
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})

    # When: monthly deposits must not be counted as returns or change the calendar boundary.
    result = run_portfolio_dca(market, _plan(
        weights={"A": 1.0}, first_month="2024-12-01", last_month="2025-01-01",
    ))

    # Then: yearly MDDs are -20% and -40%, not the full-period -52%.
    assert result.mean_annual_mdd == pytest.approx(-0.3)
    assert result.mdd == pytest.approx(-0.52)


def test_monthly_targets_change_new_buys_without_selling_old_shares() -> None:
    # Given: A doubles after the first buy; the following month targets B.
    returns = _frame(A={"2025-02-10": 1.0}, B={})
    market = make_market(returns, returns, FX, {})
    plan = PortfolioPlan(
        {"A": 1.0}, "2025-02-01", "2025-03-01", monthly_krw=1_000_000,
        annual_gain_exemption_krw=0,
        monthly_weights={"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}},
    )

    # When: the defensive target changes after A has already been bought.
    result = run_portfolio_dca(market, plan)

    # Then: old A shares remain, new cash buys B, and tax occurs at final sale.
    assert result.final_weights["A"] == pytest.approx(2 / 3)
    assert result.final_weights["B"] == pytest.approx(1 / 3)
    assert result.capital_gains_tax_krw == pytest.approx(220_000)


def test_sell_mode_uses_prior_close_and_keeps_buy_only_default() -> None:
    # Given: A doubles on the March execution close, not before funding.
    returns = _frame(A={"2025-03-03": 1.0}, B={})
    market = make_market(returns, returns, FX, {})
    targets = {"2025-02": {"A": 1.0}, "2025-03": {"A": 0.5, "B": 0.5}}
    plan = _plan(weights={"A": 1.0}, monthly_weights=targets)

    # When: both modes use the same dated contributions.
    buy_only = run_portfolio_dca(market, plan)
    selling = run_portfolio_dca(market, _plan(
        weights={"A": 1.0}, monthly_weights=targets, rebalance="sell_rebalance",
    ))

    # Then: no sale is triggered by March's as-yet-unobserved price jump.
    assert selling.rebalance_sale_proceeds_krw == 0
    assert selling.final_weights["A"] == pytest.approx(2 / 3)
    assert selling.xirr == pytest.approx(buy_only.xirr)


def test_partial_sale_removes_pooled_basis() -> None:
    # Given: December A doubles; January targets half A, half B.
    closes = kst_closes(pd.bdate_range("2024-11-25", "2025-01-31"))
    returns = pd.DataFrame(0.0, index=closes, columns=["A", "B"])
    returns.loc[kst_closes(pd.DatetimeIndex(["2024-12-16"]))[0], "A"] = 1.0
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    plan = _plan(
        first_month="2024-12-01", last_month="2025-01-01",
        weights={"A": 1.0}, rebalance="sell_rebalance",
        annual_gain_exemption_krw=200_000,
        monthly_weights={"2024-12": {"A": 1.0}, "2025-01": {"A": 0.5, "B": 0.5}},
    )

    # When
    result = run_portfolio_dca(market, plan)

    # Then: January's partial sale removes one quarter of A's KRW basis.
    assert result.rebalance_sale_proceeds_krw == pytest.approx(500_000)
    assert result.realized_gain_by_year_krw == {2025: pytest.approx(1_000_000)}
    assert result.capital_gains_tax_by_year_krw == {2025: pytest.approx(176_000)}


@pytest.mark.parametrize(
    ("band", "expected_sale"),
    [(0.0, 500_000), (0.1, 100_000), (0.2, 0)],
)
def test_sell_band_only_trades_exposure_above_target_tolerance(
    band: float, expected_sale: int,
) -> None:
    # Given: A quintupled after the February buy; March adds the same funding.
    returns = _frame(A={"2025-02-10": 4.0}, B={})
    market = make_market(returns, returns, FX, {})

    # When: the strategy sells only exposure beyond its target plus the band.
    result = run_portfolio_dca(market, _plan(
        rebalance="sell_rebalance", sell_band=band,
    ))

    # Then: the 10-point band trims 100k instead of fully rebalancing 500k.
    assert result.rebalance_sale_proceeds_krw == pytest.approx(expected_sale)


def test_same_year_gains_and_losses_net_across_etfs() -> None:
    # Given: A gains 1m in February, then B loses 1.5m after March's switch.
    returns = _frame(A={"2025-02-10": 1.0}, B={"2025-03-10": -0.5})
    market = make_market(returns, returns, FX, {})
    plan = _plan(
        weights={"A": 1.0}, last_month="2025-03-01", rebalance="sell_rebalance",
        monthly_weights={"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}},
    )

    # When
    result = run_portfolio_dca(market, plan)

    # Then: A's 220k reserved tax is not exposed to B's subsequent 50% loss.
    assert result.realized_gain_by_year_krw == {2025: pytest.approx(-390_000)}
    assert result.capital_gains_tax_krw == 0
    assert result.terminal_krw == pytest.approx(1_610_000)


def test_cross_year_sales_each_receive_one_exemption() -> None:
    # Given: A's 2024 exit gains 1m; B doubles in 2025 after the switch.
    closes = kst_closes(pd.bdate_range("2024-10-25", "2025-01-31"))
    returns = pd.DataFrame(0.0, index=closes, columns=["A", "B"])
    for day, ticker in [("2024-11-15", "A"), ("2025-01-15", "B")]:
        returns.loc[kst_closes(pd.DatetimeIndex([day]))[0], ticker] = 1.0
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    plan = _plan(
        first_month="2024-11-01", last_month="2025-01-01",
        weights={"A": 1.0}, rebalance="sell_rebalance",
        annual_gain_exemption_krw=250_000,
        monthly_weights={
            "2024-11": {"A": 1.0}, "2024-12": {"B": 1.0}, "2025-01": {"B": 1.0},
        },
    )

    # When
    result = run_portfolio_dca(market, plan)

    # Then: 2024 and 2025 are taxed independently after settlement.
    assert result.realized_gain_by_year_krw == {
        2024: pytest.approx(1_000_000), 2025: pytest.approx(3_835_000),
    }
    assert result.capital_gains_tax_by_year_krw == {
        2024: pytest.approx(165_000), 2025: pytest.approx(788_700),
    }
    assert result.paid_krw == 3_000_000


def test_sale_cash_cannot_buy_at_sale_close_or_before_settlement() -> None:
    # Given: B doubles on the March sale close and halves on settlement day.
    returns = _frame(A={}, B={"2025-03-03": 1.0, "2025-03-04": -0.5})
    market = make_market(returns, returns, FX, {})
    plan = _plan(
        weights={"A": 1.0}, rebalance="sell_rebalance",
        monthly_weights={"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}},
    )

    # When
    result = run_portfolio_dca(market, plan)

    # Then: contribution buys B at 2; settled A proceeds buy B at 1.
    assert result.rebalance_sale_proceeds_krw == pytest.approx(1_000_000)
    assert result.terminal_krw == pytest.approx(1_500_000)
    assert result.paid_krw == 2_000_000


def test_exited_etf_dividend_is_paid_once_without_reopening() -> None:
    # Given: A's February ex-date pays after the March sale of all A shares.
    price = _frame(A={"2025-02-10": -0.1}, B={})
    total = _frame(A={}, B={})
    pays = {"A": pd.DataFrame({"ex_date": ["2025-02-10"], "pay_date": ["2025-03-06"]})}
    market = make_market(price, total, FX, pays)
    plan = _plan(
        weights={"A": 1.0}, rebalance="sell_rebalance", korean_dividend_tax=False,
        monthly_weights={"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}},
    )

    # When
    result = run_portfolio_dca(market, plan)

    # Then: 15% withholding is applied once; no A shares return.
    assert result.gross_dividends_krw == pytest.approx(100_000)
    assert result.us_withheld_krw == pytest.approx(15_000)
    assert result.final_weights["A"] == 0
    assert result.terminal_krw == pytest.approx(1_985_000)


def test_transaction_cost_drags_both_sides_and_final_xirr_uses_settlement_date() -> None:
    # Given: a flat ETF bought and finally sold, each side charged 1%.
    returns = _frame(A={})
    market = make_market(returns, returns, FX, {})
    plan = _plan(weights={"A": 1.0}, last_month="2025-02-01",
                 rebalance="sell_rebalance", transaction_cost=0.01)

    # When
    result = run_portfolio_dca(market, plan)

    # Then: no extra contribution covers costs; XIRR uses the dated net sale.
    expected = 1_000_000 * 0.99 / 1.01
    funding = pd.Timestamp("2025-02-03 09:00", tz="Asia/Seoul")
    years = (result.settlement_at_kst - funding).total_seconds() / (86400 * 365.2425)
    assert result.paid_krw == 1_000_000
    assert result.terminal_krw == pytest.approx(expected)
    assert result.xirr == pytest.approx((expected / 1_000_000) ** (1 / years) - 1)


def test_swap_keeps_usd_sale_cash_without_a_second_fx_conversion() -> None:
    # Given: FX doubles after A's sale settles, before proceeds purchase B.
    returns = _frame(A={}, B={})
    fx = FX.copy()
    fx.loc[fx.index >= kst_closes(pd.DatetimeIndex(["2025-03-05"]))[0]] = 2000
    market = make_market(returns, returns, fx, {})
    plan = _plan(
        weights={"A": 1.0}, rebalance="sell_rebalance", capital_gains_rate=0,
        monthly_weights={"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}},
    )

    # When
    result = run_portfolio_dca(market, plan)

    # Then: A's $1,000 proceeds still purchase $1,000 of B.
    assert result.rebalance_sale_proceeds_krw == pytest.approx(1_000_000)
    assert result.terminal_krw == pytest.approx(4_000_000)


def test_final_close_rebalance_sale_settles_with_final_liquidation() -> None:
    # Given: the February order also occurs on the last available close.
    closes = kst_closes(pd.DatetimeIndex([
        "2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03", "2025-02-03",
    ]))
    returns = pd.DataFrame(0.0, index=closes, columns=["A", "B"])
    returns.loc[closes[-1], "A"] = 1.0
    market = make_market(returns, returns, pd.Series(1000.0, index=closes), {})
    plan = _plan(
        first_month="2025-01-01", last_month="2025-02-01",
        weights={"A": 1.0}, rebalance="sell_rebalance",
        monthly_weights={"2025-01": {"A": 1.0}, "2025-02": {"B": 1.0}},
    )

    # When
    result = run_portfolio_dca(market, plan)

    # Then: neither sale proceeds nor its 1m gain disappear at the loop edge.
    assert result.rebalance_sale_proceeds_krw == pytest.approx(2_000_000)
    assert result.capital_gain_krw == pytest.approx(1_000_000)
    assert result.terminal_krw == pytest.approx(2_780_000)


def test_buy_only_default_keeps_dated_xirr_without_sales() -> None:
    # Given: a single 1m deposit and a 10% price gain before final settlement.
    returns = _frame(A={"2025-02-10": 0.1})
    market = make_market(returns, returns, FX, {})

    # When
    result = run_portfolio_dca(market, _plan(
        weights={"A": 1.0}, last_month="2025-02-01", capital_gains_rate=0,
    ))

    # Then: default buys only, and XIRR dates the liquidation receipt.
    funding = pd.Timestamp("2025-02-03 09:00", tz="Asia/Seoul")
    years = (result.settlement_at_kst - funding).total_seconds() / (86400 * 365.2425)
    assert result.rebalance_sale_proceeds_krw == 0
    assert result.terminal_krw == pytest.approx(1_100_000)
    assert result.xirr == pytest.approx(1.1 ** (1 / years) - 1)


def test_interim_capital_tax_reduces_investor_risk_wealth() -> None:
    # Given: A doubles, then a March switch realizes a taxable 1m gain.
    returns = _frame(A={"2025-02-10": 1.0}, B={})
    market = make_market(returns, returns, FX, {})
    plan = _plan(
        weights={"A": 1.0}, rebalance="sell_rebalance",
        monthly_weights={"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}},
    )

    # When: 220k in tax is withheld from settled sale proceeds.
    result = run_portfolio_dca(market, plan)

    # Then: the after-tax account path, not only terminal XIRR, falls.
    assert result.capital_gains_tax_krw == pytest.approx(220_000)
    assert result.mdd < -0.05
    assert result.cvar95 < 0


def test_fx_spread_charges_funding_and_final_conversion_only() -> None:
    # Given: two flat ETFs, with A's settled USD sale proceeds rotating into B.
    returns = _frame(A={}, B={})
    market = make_market(returns, returns, FX, {})
    plan = _plan(
        weights={"A": 1.0}, rebalance="sell_rebalance",
        capital_gains_rate=0, fx_spread=0.01,
        monthly_weights={"2025-02": {"A": 1.0}, "2025-03": {"B": 1.0}},
    )

    # When: KRW is converted at each funding and once after liquidation.
    result = run_portfolio_dca(market, plan)

    # Then: no additional currency exchange is invented for the ETF swap.
    assert result.rebalance_sale_proceeds_krw == pytest.approx(1_000_000 / 1.01)
    assert result.terminal_krw == pytest.approx(2_000_000 / 1.01 * 0.99)


def test_daily_kst_risk_path_excludes_the_next_month_deposit() -> None:
    # Given: A falls 20% in February; March brings another 1m of external cash.
    returns = _frame(A={"2025-02-10": -0.2})
    market = make_market(returns, returns, FX, {})

    # When: monthly DCA produces the same per-session risk path used by MDD.
    result = run_portfolio_dca(market, _plan(
        weights={"A": 1.0}, last_month="2025-03-01",
    ))

    # Then: KST observations include the loss but not a false deposit gain.
    loss = kst_closes(pd.DatetimeIndex(["2025-02-10"]))[0]
    march_buy = kst_closes(pd.DatetimeIndex(["2025-03-03"]))[0]
    assert result.daily_twr_krw.loc[loss] == pytest.approx(-0.2)
    assert result.daily_twr_krw.loc[march_buy] == pytest.approx(0.0)
