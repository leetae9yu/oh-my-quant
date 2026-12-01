"""Causal monthly features and labels shared by allocation regressors."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from omq.strategies.mean_reversion import RISK_TICKERS
from omq.strategies.risk_switch import LOOKBACK_SESSIONS


@dataclass(frozen=True, slots=True)
class RidgePanel:
    usd_returns: pd.DataFrame
    krw_returns: pd.DataFrame
    fx: pd.Series
    rates: pd.DataFrame


@dataclass(frozen=True, slots=True)
class MonthlySamples:
    months: pd.DatetimeIndex
    fundings: list[pd.Timestamp]
    features: np.ndarray
    targets: np.ndarray
    label_ends: list[pd.Timestamp | None]

    def available(self, index: int) -> list[int]:
        """Only labels whose next buy close preceded this month's KST funding."""
        return [
            j for j, end in enumerate(self.label_ends[:index])
            if end is not None and end < self.fundings[index]
        ]


def monthly_samples(
    data: RidgePanel, first_month: str, last_month: str,
    horizon_months: int = 1,
) -> MonthlySamples:
    """Build lagged features and next-buy KRW labels at a fixed month horizon."""
    closes = pd.DatetimeIndex(data.usd_returns.index)
    usd = data.usd_returns.loc[:, [*RISK_TICKERS, "BIL"]].to_numpy(dtype=float)
    krw = data.krw_returns.loc[:, list(RISK_TICKERS)].to_numpy(dtype=float)
    wealth = np.cumprod(1 + krw, axis=0)
    fx = data.fx.reindex(closes).to_numpy(dtype=float)
    us_days = closes.tz_convert("America/New_York").tz_localize(None).normalize()
    rate_table = data.rates.set_index("date")[["3 Mo", "20 Yr"]]
    rates = (
        rate_table.reindex(rate_table.index.union(us_days))
        .ffill().reindex(us_days).to_numpy(dtype=float) / 100
    )
    months = pd.date_range(first_month, last_month, freq="MS")
    fundings = [
        (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for month in months
    ]
    buys = [int(closes.searchsorted(funding, side="right")) for funding in fundings]
    features = np.empty((len(months), 8), dtype=float)
    targets = np.full((len(months), len(RISK_TICKERS)), np.nan)
    label_ends: list[pd.Timestamp | None] = [None] * len(months)
    for i, buy in enumerate(buys):
        if buy < LOOKBACK_SESSIONS + 2:
            raise ValueError(f"No lagged feature history before {fundings[i]}")
        past = np.prod(1 + usd[buy - LOOKBACK_SESSIONS:buy], axis=0) - 1
        fx_movement = fx[buy - 2] / fx[buy - 2 - LOOKBACK_SESSIONS] - 1
        features[i] = [*past, fx_movement, *rates[buy - 2]]
        next_month = i + horizon_months
        if next_month < len(buys) and buys[next_month] < len(closes):
            targets[i] = wealth[buys[next_month]] / wealth[buy] - 1
            label_ends[i] = closes[buys[next_month]]
    return MonthlySamples(months, fundings, features, targets, label_ends)
