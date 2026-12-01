"""Print estimated after-tax 2000-01 DCA benchmarks and proxy overlap errors.

Pre-inception TLT/BIL distributions are estimates, not historical ETF cash flows.
Gold has no modeled payout; SPY/QQQ and post-inception ETFs use CRSP records.
"""

import csv
import sys
from pathlib import Path

import pandas as pd

from omq.data.panel import kst_closes
from omq.data.synthetic_distributions import bond_distributions
from omq.engine.portfolio_dca import PortfolioPlan, make_market, run_portfolio_dca
from scripts.run_dotcom_benchmarks import BENCHMARKS
from scripts.run_portfolio_backtests import (
    PERMNOS,
    PORTFOLIOS,
    etf_frame,
    distributions,
    panel,
    proxied,
    usdkrw,
)

ROOT = Path(__file__).resolve().parents[1]
yields = pd.read_parquet(ROOT / "data/raw/treasury_yields.parquet")
actual_total = etf_frame("ret")
actual_price = etf_frame("retx")
closes = pd.DatetimeIndex(panel.index)
first_etf = {
    ticker: pd.DatetimeIndex(actual_total[ticker].dropna().index)[0]
    for ticker in ("TLT", "BIL")
}
estimated, synthetic_dates = bond_distributions(closes, yields, first_etf)
total = actual_total.combine_first(proxied[list(PERMNOS)])
price = actual_price.combine_first(total) - estimated.reindex(
    columns=total.columns, fill_value=0.0
)
pay_dates = {
    ticker: pd.concat([
        distributions.loc[distributions["permno"] == permno, ["ex_date", "pay_date"]],
        synthetic_dates.get(ticker, pd.DataFrame(columns=["ex_date", "pay_date"])),
    ], ignore_index=True)
    for ticker, permno in PERMNOS.items()
}
market = make_market(price, total, usdkrw, pay_dates)


def _overlap_errors() -> None:
    """Compare yield-conditioned payouts with actual ETF payouts in full listing years."""
    modeled, modeled_dates = bond_distributions(
        closes, yields,
        {ticker: closes[-1] + pd.Timedelta(days=1) for ticker in ("TLT", "BIL")},
    )
    years = closes.tz_convert("America/New_York").year
    for ticker in ("TLT", "BIL"):
        first_full_year = first_etf[ticker].tz_convert("America/New_York").year + 1
        observed = (actual_total[ticker] - actual_price[ticker]).fillna(0)
        included = years >= first_full_year
        actual_by_year = observed[included].groupby(years[included]).sum()
        modeled_by_year = modeled[ticker][included].groupby(years[included]).sum()
        difference = (modeled_by_year - actual_by_year) * 100
        print(
            f"{ticker} full years {len(difference)}: "
            + f"payout yield MAE {difference.abs().mean():.2f}pp, "
            + f"bias {difference.mean():+.2f}pp, "
            + f"max {difference.abs().max():.2f}pp",
            file=sys.stderr,
        )
        start = f"{first_full_year}-01-01"
        plan = PortfolioPlan(
            {ticker: 1.0}, start, "2025-12-01", monthly_krw=500_000
        )
        observed_market = make_market(
            actual_price[[ticker]], actual_total[[ticker]], usdkrw,
            {ticker: pay_dates[ticker]},
        )
        modeled_market = make_market(
            actual_total[[ticker]] - modeled[[ticker]],
            actual_total[[ticker]], usdkrw, {ticker: modeled_dates[ticker]},
        )
        observed_xirr = run_portfolio_dca(observed_market, plan).xirr
        modeled_xirr = run_portfolio_dca(modeled_market, plan).xirr
        print(
            f"{ticker} {first_full_year}-2025 after-tax XIRR: "
            + f"actual {observed_xirr:.2%}, modeled {modeled_xirr:.2%}, "
            + f"error {(modeled_xirr - observed_xirr) * 100:+.2f}pp",
            file=sys.stderr,
        )


if __name__ == "__main__":
    _overlap_errors()
    average_payouts = estimated.copy()
    years = closes.tz_convert("America/New_York").year
    for ticker in ("TLT", "BIL"):
        first_full_year = first_etf[ticker].tz_convert("America/New_York").year + 1
        actual_yield = (actual_total[ticker] - actual_price[ticker]).fillna(0)
        included = years >= first_full_year
        annual = actual_yield[included].groupby(years[included]).sum()
        flat_monthly = float(annual.mean()) / 12
        proxy_ex_dates = kst_closes(pd.DatetimeIndex(synthetic_dates[ticker]["ex_date"]))
        average_payouts.loc[proxy_ex_dates, ticker] = flat_monthly
        print(
            f"{ticker} post-listing mean payout yield {annual.mean():.2%}/year "
            + "(look-ahead sensitivity only)",
            file=sys.stderr,
        )
    average_market = make_market(
        actual_price.combine_first(total) - average_payouts.reindex(
            columns=total.columns, fill_value=0.0
        ),
        total, usdkrw, pay_dates,
    )
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "basis", "portfolio", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "us_withheld_krw", "post_listing_mean_xirr_sensitivity",
    ))
    for name in BENCHMARKS:
        plan = PortfolioPlan(
            PORTFOLIOS[name], "2000-01-01", "2025-12-01",
            monthly_krw=500_000, rebalance="buy_underweight",
        )
        result = run_portfolio_dca(market, plan)
        mean_xirr = run_portfolio_dca(average_market, plan).xirr
        writer.writerow((
            "estimated_after_tax_with_proxies", name,
            result.paid_krw, result.terminal_krw, result.xirr,
            result.vol, result.mdd, result.cvar95, result.us_withheld_krw, mean_xirr,
        ))
