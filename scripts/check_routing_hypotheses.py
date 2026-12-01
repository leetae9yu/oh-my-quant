"""Simulated test of routing hypotheses H1-H3a against the filter router.

Usage: uv run python -m scripts.check_routing_hypotheses OUT_DIR [PATHS]
All variants use the causal filter from the generating model, a 10pp sell
band and exemption harvesting; thresholds were fixed before running.
BASE: bull QQQ100, bear GLD50/BIL50, filter probability > 0.5.
H1a/H1b: bull QQQ70/QLD30 or QQQ50/QLD50.
H2: bear target BIL100 while the trailing 52-week SPY vs 20Y-change
    correlation is negative (co-decline era), else GLD50/BIL50.
H3a: bear when filter probability exceeds the chain's stationary
     non-bull share instead of 0.5.
COMBO: H1a + H2 + H3a. Writes paths.csv and summary.csv.
"""

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, run_portfolio_dca, strict_spy_qqq_gates,
)
from omq.models.factors import FactorModel, filter_probabilities, stock_bond_eras, weekly
from omq.models.scenarios import compose_labeled
from omq.models.synthetic_market import build_market
from omq.strategies.hedge_routing import Weights
from omq.strategies.model_candidates import qld_vol_target
from omq.strategies.regime_routing import (
    BULL, monthly_signal, regime_roles, route_by_era, stationary_bear_share,
)
from scripts.check_scenarios import SCENARIOS

FIRST, LAST = "2030-02-01", "2049-12-01"
MODEL_FILE = Path("/tmp") / "omq_probability_model.pkl"
BASE = PortfolioPlan({"QQQ": 1.0}, FIRST, LAST, transaction_cost=0.001, fx_spread=0.001)
DEFENSIVE: Weights = {"GLD": 0.5, "BIL": 0.5}
CASH: Weights = {"BIL": 1.0}
BULLS: dict[str, Weights] = {
    "QQQ100": {"QQQ": 1.0}, "QQQ70_QLD30": {"QQQ": 0.7, "QLD": 0.3},
    "QQQ50_QLD50": {"QQQ": 0.5, "QLD": 0.5},
}
VARIANTS: dict[str, tuple[str, bool, bool]] = {
    "BASE": ("QQQ100", False, False),
    "H1a_bull_QLD30": ("QQQ70_QLD30", False, False),
    "H1b_bull_QLD50": ("QQQ50_QLD50", False, False),
    "H2_era_cash": ("QQQ100", True, False),
    "H3a_stationary_threshold": ("QQQ100", False, True),
    "COMBO": ("QQQ70_QLD30", True, True),
}


def routed_plans(
    model: FactorModel, factors: np.ndarray, closes: pd.DatetimeIndex,
    first: str, last: str, base: PortfolioPlan,
) -> dict[str, PortfolioPlan]:
    x = weekly(factors)
    roles = regime_roles(model.hmm)
    bear_prob = filter_probabilities(x, model.hmm)[:, roles != BULL].sum(axis=1)
    threshold = stationary_bear_share(model.hmm)
    era = monthly_signal(closes, stock_bond_eras(x).astype(bool), first, last)
    plain = monthly_signal(closes, bear_prob > 0.5, first, last)
    early = monthly_signal(closes, bear_prob > threshold, first, last)
    out: dict[str, PortfolioPlan] = {}
    for name, (bull, use_era, use_early) in VARIANTS.items():
        signal = early if use_early else plain
        era_flags = era if use_era else {month: False for month in signal}
        schedule = route_by_era(signal, era_flags, BULLS[bull], DEFENSIVE, CASH)
        out[name] = replace(
            base, weights=schedule[first[:7]], monthly_weights=schedule,
            rebalance="sell_rebalance", sell_band=0.10, harvest_exemption=True,
        )
    return out


def _reference(market: PortfolioMarket) -> PortfolioPlan:
    qld12 = qld_vol_target(market, FIRST, LAST, 0.12, 0.50)
    return replace(
        BASE, weights=qld12[FIRST[:7]], monthly_weights=qld12,
        rebalance="sell_rebalance", sell_band=0.10,
    )


def _path(job: tuple[str, int]) -> list[dict[str, object]]:
    name, seed = job
    with MODEL_FILE.open("rb") as handle:
        model, days, start_yields, start_fx = pickle.load(handle)
    factors, _ = compose_labeled(model, days, SCENARIOS[name], np.random.default_rng(seed))
    calendar = pd.bdate_range("2030-01-01", periods=len(factors) + 1)
    market = build_market(model, factors, start_yields, start_fx, "", calendar=calendar)
    spy = run_portfolio_dca(market, replace(BASE, weights={"SPY": 1.0}))
    qqq = run_portfolio_dca(market, BASE)
    candidates = routed_plans(model, factors, market.closes, FIRST, LAST, BASE)
    candidates["REF_QLD12_band10"] = _reference(market)
    rows: list[dict[str, object]] = []
    for candidate, plan in candidates.items():
        result = run_portfolio_dca(market, plan)
        gates = strict_spy_qqq_gates(result, spy, qqq)
        rows.append({
            "scenario": name, "seed": seed, "candidate": candidate,
            "xirr": result.xirr, "qqq_xirr": qqq.xirr, "vol": result.vol,
            "mdd": result.mdd, "cvar95": result.cvar95,
            "beats_qqq": gates[0], "vol_ok": gates[1], "mdd_ok": gates[2],
            "cvar_ok": gates[3], "strict": all(gates),
        })
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    paths = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    out.mkdir(parents=True, exist_ok=True)
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Run scripts.check_strategy_probabilities first to fit the model")
    jobs = [(name, seed) for name in SCENARIOS for seed in range(paths)]
    # Two workers keep the shared 4-core host below the user's 95% CPU cap.
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for chunk in pool.map(_path, jobs, chunksize=4) for row in chunk]
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "paths.csv", index=False)
    frame["gap_pp"] = 100 * (frame["xirr"] - frame["qqq_xirr"])
    summary = frame.groupby("candidate").agg(
        strict=("strict", "mean"), beats_qqq=("beats_qqq", "mean"),
        vol_ok=("vol_ok", "mean"), mdd_ok=("mdd_ok", "mean"), cvar_ok=("cvar_ok", "mean"),
        median_gap_pp=("gap_pp", "median"),
    )
    summary["strict_when_qqq_above_15pct"] = (
        frame[frame["qqq_xirr"] > 0.15].groupby("candidate")["strict"].mean()
    )
    by_scenario = frame.pivot_table(index="candidate", columns="scenario", values="strict")
    summary.join(by_scenario).round(3).sort_values("strict", ascending=False).to_csv(
        out / "summary.csv",
    )


if __name__ == "__main__":
    main()
