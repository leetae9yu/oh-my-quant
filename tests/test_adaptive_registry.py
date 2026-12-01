import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_registry import Cadence, decision_dates, primary_identifiers, registered_policies


def test_initial_funding_and_holiday_mapping_have_one_causal_order_per_close() -> None:
    # Given: Monday is a US holiday; the investor first contributes Monday.
    closes = kst_closes(pd.DatetimeIndex(["2024-08-30", "2024-09-03", "2024-09-04", "2024-09-30"]))
    price = np.ones((len(closes), 1))
    market = PortfolioMarket(
        closes, ("SPY",), price, np.zeros_like(price), {},
        closes.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        np.ones(len(closes)), np.ones(len(closes)),
    )
    # When
    dates = decision_dates(market, Cadence.DAILY, "2024-09-01", "2024-09-01")
    # Then: initial funding is retained, no stale pre-account Saturday order.
    assert dates[0] == pd.Timestamp("2024-09-02 09:00", tz="Asia/Seoul")
    executions = market.closes.searchsorted(pd.DatetimeIndex(dates), side="right")
    assert len(set(executions.tolist())) == len(dates)
    assert all(market.closes[int(position)] > at for position, at in zip(executions, dates, strict=True))


def test_registered_family_retains_all_mechanism_and_timing_slots() -> None:
    # Given / When
    policies, comparisons = registered_policies(), primary_identifiers()
    # Then: these machine-consumed identities determine multiplicity dimensions.
    assert len(policies) == len({policy.name for policy in policies}) == 48
    assert len(comparisons) == len(set(comparisons)) == 72
    assert {policy.mechanism for policy in policies} == {f"P{n:02d}" for n in range(1, 25)}
