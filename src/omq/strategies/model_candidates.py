"""Fixed candidate policies re-expressed on any PortfolioMarket.

Every schedule uses only closes before each KST funding (the engine buys at
the next close). Parameters match the historical experiments they come from.
"""

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioMarket
from omq.strategies.hedge_routing import Weights, core_with_hedge, fundings


def _signal_close(market: PortfolioMarket, funding: pd.Timestamp) -> int:
    return int(market.closes.searchsorted(funding, side="right")) - 1


def _total_returns(market: PortfolioMarket, ticker: str) -> np.ndarray:
    asset = market.tickers.index(ticker)
    price = market.price[:, asset]
    gross = np.r_[np.nan, price[1:] / price[:-1]] + np.r_[0.0, market.dividend[1:, asset]]
    return gross - 1


def qld_vol_target(
    market: PortfolioMarket, first: str, last: str,
    target: float, cap: float, quarterly: bool = True,
) -> dict[str, Weights]:
    """QLD weight min(cap, target / 63-session realized vol), rest GLD50/BIL50.

    Updated at each Jan/Apr/Jul/Oct funding (and the first) when quarterly.
    """
    returns = _total_returns(market, "QLD")
    schedule: dict[str, Weights] = {}
    weight = cap
    for i, funding in enumerate(fundings(first, last)):
        if i == 0 or not quarterly or funding.month in (1, 4, 7, 10):
            end = _signal_close(market, funding)
            window = returns[max(1, end - 62):end + 1]
            vol = float(np.std(window, ddof=1) * np.sqrt(252)) if len(window) > 20 else 1.0
            weight = min(cap, target / vol) if vol > 0 else cap
        schedule[f"{funding:%Y-%m}"] = {"QLD": weight} | {
            "GLD": (1 - weight) / 2, "BIL": (1 - weight) / 2,
        }
    return schedule


def trend_hedge_glide(
    market: PortfolioMarket, first: str, last: str,
    start_core: float = 0.4, years: float = 10.0,
) -> dict[str, Weights]:
    """Glide QQQ from start_core to 100%; the hedge follows GLD/TLT trends."""
    gld, tlt = _total_returns(market, "GLD"), _total_returns(market, "TLT")
    schedule: dict[str, Weights] = {}
    for age, funding in enumerate(fundings(first, last)):
        core = min(1.0, start_core + (1 - start_core) * age / (12 * years))
        if core >= 1:
            schedule[f"{funding:%Y-%m}"] = {"QQQ": 1.0}
            continue
        end = _signal_close(market, funding)
        ranked = []
        for ticker, series in (("GLD", gld), ("TLT", tlt)):
            if end >= 200:
                long_run = float(np.prod(1 + series[end - 199:end + 1]))
                recent = float(np.prod(1 + series[end - 125:end + 1]))
                if long_run > 1:
                    ranked.append((recent, ticker))
        hedge = {"GLD": 1.0} if end < 200 else ({max(ranked)[1]: 1.0} if ranked else {"BIL": 1.0})
        schedule[f"{funding:%Y-%m}"] = core_with_hedge(core, hedge)
    return schedule
