"""Fixed 126-completed-session USD relative momentum between XLK and gold."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from typing_extensions import override

from omq.engine.portfolio_dca import PortfolioMarket

LOOKBACK_SESSIONS: Final = 126


@dataclass(frozen=True, slots=True)
class SignalDataError(ValueError):
    funding: pd.Timestamp
    problem: str

    @override
    def __str__(self) -> str:
        return f"{self.problem} before {self.funding}"


def monthly_xlk_gold_momentum(
    market: PortfolioMarket, first_month: str, last_month: str,
) -> dict[str, dict[str, float]]:
    """Select 90% XLK only on a strict USD total-return win, otherwise gold."""
    xlk, gold = (market.tickers.index(ticker) for ticker in ("XLK", "GLD"))
    schedule: dict[str, dict[str, float]] = {}
    for month in pd.date_range(first_month, last_month, freq="MS"):
        funding = (
            (month + pd.offsets.BDay(0)).tz_localize("Asia/Seoul")
            + pd.Timedelta(hours=9)
        )
        buy = int(market.closes.searchsorted(funding, side="right"))
        first = buy - 1 - LOOKBACK_SESSIONS
        if first < 1 or buy >= len(market.closes):
            raise SignalDataError(funding, f"No {LOOKBACK_SESSIONS}-session history")
        window = slice(first, buy - 1)
        total_returns = (
            market.price[window, [xlk, gold]]
            / market.price[first - 1:buy - 2, [xlk, gold]]
            - 1 + market.dividend[window, [xlk, gold]]
        )
        if not np.isfinite(total_returns).all():
            raise SignalDataError(funding, "Missing XLK or GLD signal return")
        xlk_total = float(np.prod(1 + total_returns[:, 0]))
        gold_total = float(np.prod(1 + total_returns[:, 1]))
        winner = "XLK" if xlk_total > gold_total else "GLD"
        schedule[f"{month:%Y-%m}"] = {winner: 0.9, "BIL": 0.1}
    return schedule
