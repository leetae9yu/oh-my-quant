"""Local daily learning proxies and executable holding-period labels.

Learning proxies are never substituted for unlisted QLD execution prices.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket, make_market
from omq.models.structural import bill_return, leveraged_return
from omq.strategies.hedge_routing import fundings
from scripts.run_routing_multi import daily_inputs

ROOT = Path(__file__).resolve().parents[3]
TICKERS = ("SPY", "QQQ", "GLD", "BIL", "QLD")
PERMNOS = {"SPY": 84398, "QQQ": 86755, "GLD": 90448, "BIL": 92027}


@dataclass(frozen=True, slots=True)
class LearningDaily:
    returns: pd.DataFrame
    sources: pd.DataFrame


@dataclass(frozen=True, slots=True)
class HoldingPanel:
    funding: pd.DatetimeIndex
    execution: pd.DatetimeIndex
    label_end: pd.DatetimeIndex
    returns: pd.DataFrame


def learning_daily() -> LearningDaily:
    """Actual total returns override declared proxies only on observed dates."""
    inputs = daily_inputs()
    days = pd.DatetimeIndex(inputs.index)
    dt = np.r_[np.nan, np.diff(days.to_numpy()) / np.timedelta64(1, "D")] / 365.25
    rates = inputs["bill"].to_numpy(dtype=float)
    total = pd.DataFrame({
        "SPY": np.expm1(inputs["market"]),
        "QQQ": np.expm1(inputs["nasdaq"]),
        "GLD": inputs["gold"].pct_change() - 0.004 * dt,
        "BIL": bill_return(rates, dt, 0.0014),
    }, index=days)
    source = pd.DataFrame({
        "SPY": "market_proxy", "QQQ": "nasdaq_proxy",
        "GLD": "gold_proxy_fee", "BIL": "bill_proxy_fee",
    }, index=days)
    raw = pd.read_parquet(ROOT / "data/raw/crsp_etf_daily.parquet")
    for ticker, permno in PERMNOS.items():
        actual = raw.loc[raw["permno"] == permno].set_index("date")["ret"].reindex(days)
        total[ticker] = actual.combine_first(total[ticker])
        source.loc[actual.notna(), ticker] = "actual_etf"
    total["QLD"] = leveraged_return(
        total["QQQ"].to_numpy(dtype=float), rates, dt, 2.0, 0.0095, 0.01,
    )
    source["QLD"] = "qld_structural_hypothetical"
    qld = pd.read_parquet(ROOT / "data/raw/crsp_qld_daily.parquet").set_index("date")
    actual_qld = qld["ret"].reindex(days)
    total["QLD"] = actual_qld.combine_first(total["QLD"])
    source.loc[actual_qld.notna(), "QLD"] = "actual_etf"
    # The first row has no previous close for accrual or gold returns.
    total, source = total.iloc[1:], source.iloc[1:]
    if not np.isfinite(total.to_numpy(dtype=float)).all() or (total <= -1).any().any():
        raise ValueError("Learning returns contain missing or invalid observations")
    closes = kst_closes(pd.DatetimeIndex(total.index))
    return LearningDaily(total.set_axis(closes), source.set_axis(closes))


def holding_panel(daily: LearningDaily) -> HoldingPanel:
    """Entry-close to next entry-close returns, with explicit label maturity."""
    funding = pd.DatetimeIndex(fundings("1973-02-01", "2026-01-01"))
    closes = pd.DatetimeIndex(daily.returns.index)
    entry = np.asarray(closes.searchsorted(funding, side="right"), dtype=np.int64)
    valid_entries = (entry[:-1] > 0) & (entry[:-1] < len(closes))
    decisions = funding[:-1][valid_entries]
    starts = entry[:-1][valid_entries]
    ends = entry[1:][valid_entries]
    prefix = np.log1p(daily.returns.to_numpy(dtype=float)).cumsum(axis=0)
    labels = np.full((len(starts), len(TICKERS)), np.nan)
    end_dates: list[pd.Timestamp | None] = []
    for row, (start, end) in enumerate(zip(starts, ends, strict=True)):
        if end < len(closes):
            labels[row] = np.expm1(prefix[end] - prefix[start])
            end_dates.append(closes[end])
        else:
            end_dates.append(None)
    months = pd.PeriodIndex(decisions.tz_localize(None), freq="M")
    return HoldingPanel(
        decisions, closes[starts], pd.DatetimeIndex(end_dates, tz="Asia/Seoul"),
        pd.DataFrame(labels, index=months, columns=list(TICKERS)),
    )


def calendar_monthly(daily: LearningDaily) -> pd.DataFrame:
    """Calendar-month total returns for valuation; omit the partial first month."""
    days = pd.DatetimeIndex(daily.returns.index).tz_convert("America/New_York")
    months = days.tz_localize(None).to_period("M")
    return (1 + daily.returns).groupby(months).prod().sub(1).iloc[1:]


@cache
def execution_markets() -> dict[str, PortfolioMarket]:
    """Extend canonical ETF/proxy markets with observed QLD, never synthetic QLD."""
    from scripts.run_portfolio_backtests import etf_frame, usdkrw
    from scripts.run_taxed_dotcom_benchmarks import pay_dates, price, total

    qld = pd.read_parquet(ROOT / "data/raw/crsp_qld_daily.parquet").set_index("date")
    qld.index = kst_closes(pd.DatetimeIndex(qld.index))
    distributions = pd.read_parquet(ROOT / "data/raw/crsp_qld_distributions.parquet")
    payment = {**pay_dates, "QLD": distributions[["ex_date", "pay_date"]]}
    return {
        "estimated_2000": make_market(
            price.assign(QLD=qld["retx"].reindex(price.index)),
            total.assign(QLD=qld["ret"].reindex(total.index)), usdkrw, payment,
        ),
        "actual_2007": make_market(
            etf_frame("retx").assign(QLD=qld["retx"].reindex(price.index)),
            etf_frame("ret").assign(QLD=qld["ret"].reindex(price.index)), usdkrw, payment,
        ),
    }
