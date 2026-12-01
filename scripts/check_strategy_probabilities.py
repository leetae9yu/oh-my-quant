"""Four-gate pass probabilities of candidate strategies on simulated markets.

Usage: uv run python -m scripts.check_strategy_probabilities OUT_DIR [PATHS]
Each path is a 20-year 500k KRW monthly DCA on a synthetic market drawn by
the factor model (bootstrap with stock-bond eras). On the same path every
candidate is compared with SPY100 and QQQ100 using the strict four gates.
Writes paths.csv (per path metrics) and probabilities.csv (per scenario and
candidate: pass rate, each gate's rate, median XIRR gap to QQQ).
"""

import pickle
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, run_portfolio_dca, strict_spy_qqq_gates,
)
from omq.models.factor_data import load_factor_history
from omq.models.factors import fit_factor_model
from omq.models.scenarios import compose
from omq.models.synthetic_market import build_market
from omq.strategies.hedge_routing import core_with_hedge, glide_schedule
from omq.strategies.model_candidates import qld_vol_target, trend_hedge_glide
from scripts.check_scenarios import SCENARIOS, _fx_level

ROOT = Path(__file__).resolve().parents[1]
FIRST, LAST = "2030-02-01", "2049-12-01"
MODEL_FILE = Path("/tmp") / "omq_probability_model.pkl"
BASE = PortfolioPlan(
    {"QQQ": 1.0}, FIRST, LAST, transaction_cost=0.001, fx_spread=0.001,
)
HEDGES = ("GLD", "TLT", "BIL")


def _candidates(market: PortfolioMarket) -> dict[str, PortfolioPlan]:
    static = core_with_hedge(0.8, {"GLD": 0.5, "BIL": 0.5})
    glide = glide_schedule(FIRST, LAST, 0.4, 10.0)
    trend = trend_hedge_glide(market, FIRST, LAST)
    qld8 = qld_vol_target(market, FIRST, LAST, 0.08, 0.35)
    qld12 = qld_vol_target(market, FIRST, LAST, 0.12, 0.50)
    qld16 = qld_vol_target(market, FIRST, LAST, 0.16, 0.70)
    band = replace(BASE, rebalance="sell_rebalance", sell_band=0.10)
    hedge_sell = replace(BASE, rebalance="sell_rebalance", sellable=HEDGES)
    return {
        "QQQ100_harvest": replace(BASE, harvest_exemption=True),
        "QQQ80_GLD10_BIL10": replace(BASE, weights=static),
        "SPY50_QQQ50": replace(BASE, weights={"SPY": 0.5, "QQQ": 0.5}),
        "QQQ80_GLD20": replace(BASE, weights={"QQQ": 0.8, "GLD": 0.2}),
        "glide_buyonly": replace(BASE, weights=glide[FIRST[:7]], monthly_weights=glide),
        "trend_glide_hedgesell_harvest": replace(
            hedge_sell, weights=trend[FIRST[:7]], monthly_weights=trend, harvest_exemption=True,
        ),
        "QLD_vol8_cap35_band10": replace(band, weights=qld8[FIRST[:7]], monthly_weights=qld8),
        "QLD_vol12_cap50_band10": replace(band, weights=qld12[FIRST[:7]], monthly_weights=qld12),
        "QLD_vol16_cap70_band10": replace(band, weights=qld16[FIRST[:7]], monthly_weights=qld16),
        "QQQ70_QLD30": replace(BASE, weights={"QQQ": 0.7, "QLD": 0.3}),
    }


def _path(job: tuple[str, int]) -> list[dict[str, object]]:
    name, seed = job
    with MODEL_FILE.open("rb") as handle:
        model, days, start_yields, start_fx = pickle.load(handle)
    factors = compose(model, days, SCENARIOS[name], np.random.default_rng(seed))
    calendar = pd.bdate_range("2030-01-01", periods=len(factors) + 1)
    market = build_market(model, factors, start_yields, start_fx, "", calendar=calendar)
    spy = run_portfolio_dca(market, replace(BASE, weights={"SPY": 1.0}))
    qqq = run_portfolio_dca(market, BASE)
    rows: list[dict[str, object]] = []
    for candidate, plan in _candidates(market).items():
        result = run_portfolio_dca(market, plan)
        gates = strict_spy_qqq_gates(result, spy, qqq)
        rows.append({
            "scenario": name, "seed": seed, "candidate": candidate,
            "xirr": result.xirr, "vol": result.vol, "mdd": result.mdd,
            "cvar95": result.cvar95, "qqq_xirr": qqq.xirr, "spy_vol": spy.vol,
            "spy_mdd": spy.mdd, "spy_cvar95": spy.cvar95,
            "beats_qqq": gates[0], "vol_ok": gates[1], "mdd_ok": gates[2],
            "cvar_ok": gates[3], "strict": all(gates),
        })
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    paths = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    out.mkdir(parents=True, exist_ok=True)
    history = load_factor_history(ROOT)
    model = fit_factor_model(history.daily, history.yields, states=4)
    with MODEL_FILE.open("wb") as handle:
        pickle.dump((model, history.days, model.theta.copy(), _fx_level("2025-12-01")), handle)
    jobs = [(name, seed) for name in SCENARIOS for seed in range(paths)]
    # Two workers keep the shared 4-core host below the user's 95% CPU cap.
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for chunk in pool.map(_path, jobs, chunksize=4) for row in chunk]
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "paths.csv", index=False)
    frame["gap_pp"] = 100 * (frame["xirr"] - frame["qqq_xirr"])
    aggregate: Callable[[pd.Series], float] = lambda s: float(s.mean())
    table = frame.groupby(["scenario", "candidate"], sort=False).agg(
        paths=("strict", "size"), strict=("strict", aggregate),
        beats_qqq=("beats_qqq", aggregate), vol_ok=("vol_ok", aggregate),
        mdd_ok=("mdd_ok", aggregate), cvar_ok=("cvar_ok", aggregate),
        median_gap_pp=("gap_pp", "median"),
    ).round(3)
    table.to_csv(out / "probabilities.csv")


if __name__ == "__main__":
    main()
