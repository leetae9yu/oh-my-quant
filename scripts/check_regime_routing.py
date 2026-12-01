"""Regime routing on simulated paths: oracle, one-month-ahead oracle, filter.

Usage: uv run python -m scripts.check_regime_routing OUT_DIR [PATHS]
Routers (fixed before running): bull months buy QQQ100; bear/crisis months
buy either DEF (GLD50/BIL50) or QLD8 (QLD vol-target 8%/cap 35%, rest
GLD/BIL). Modes: buy-only, or a 10pp sell band; every router also harvests
the annual exemption. Signals: `oracle` = true regime of the last complete
week, `ahead` = true regime one month later (unattainable upper bound),
`filter` = causal forward probability from the generating model. Writes
paths.csv and summary.csv (pass rates overall and on paths with QQQ XIRR
above 15%).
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
from omq.models.factors import FactorModel, filter_probabilities, weekly
from omq.models.scenarios import compose_labeled
from omq.models.synthetic_market import build_market
from omq.strategies.hedge_routing import Weights
from omq.strategies.model_candidates import qld_vol_target
from omq.strategies.regime_routing import BULL, monthly_signal, regime_roles, route
from scripts.check_scenarios import SCENARIOS

FIRST, LAST = "2030-02-01", "2049-12-01"
MODEL_FILE = Path("/tmp") / "omq_probability_model.pkl"
BASE = PortfolioPlan({"QQQ": 1.0}, FIRST, LAST, transaction_cost=0.001, fx_spread=0.001)
DEFENSIVE: Weights = {"GLD": 0.5, "BIL": 0.5}
WEEKS_AHEAD = 4


def _bear_weeks(model: FactorModel, factors: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    roles = regime_roles(model.hmm)
    truth = roles[labels] != BULL
    ahead = np.r_[truth[WEEKS_AHEAD:], np.repeat(truth[-1], WEEKS_AHEAD)]
    probs = filter_probabilities(weekly(factors), model.hmm)
    filtered = probs[:, roles != BULL].sum(axis=1) > 0.5
    return {"oracle": truth, "ahead": ahead, "filter": filtered}


def plans(
    market: PortfolioMarket, closes: pd.DatetimeIndex, bear_weeks: dict[str, np.ndarray],
) -> dict[str, PortfolioPlan]:
    qld = qld_vol_target(market, FIRST, LAST, 0.08, 0.35)
    out: dict[str, PortfolioPlan] = {}
    for signal_name, weeks in bear_weeks.items():
        signal = monthly_signal(closes, weeks, FIRST, LAST)
        for bear_name, bear in (
            ("DEF", {m: DEFENSIVE for m in signal}), ("QLD8", qld),
        ):
            schedule = route(signal, {"QQQ": 1.0}, bear)
            plan = replace(
                BASE, weights=schedule[FIRST[:7]], monthly_weights=schedule,
                harvest_exemption=True,
            )
            out[f"{signal_name}_{bear_name}_buyonly"] = plan
            out[f"{signal_name}_{bear_name}_band10"] = replace(
                plan, rebalance="sell_rebalance", sell_band=0.10,
            )
    band = replace(BASE, rebalance="sell_rebalance", sell_band=0.10)
    qld12 = qld_vol_target(market, FIRST, LAST, 0.12, 0.50)
    out["REF_QLD12_band10"] = replace(band, weights=qld12[FIRST[:7]], monthly_weights=qld12)
    return out


def _path(job: tuple[str, int]) -> list[dict[str, object]]:
    name, seed = job
    with MODEL_FILE.open("rb") as handle:
        model, days, start_yields, start_fx = pickle.load(handle)
    factors, labels = compose_labeled(model, days, SCENARIOS[name], np.random.default_rng(seed))
    calendar = pd.bdate_range("2030-01-01", periods=len(factors) + 1)
    market = build_market(model, factors, start_yields, start_fx, "", calendar=calendar)
    spy = run_portfolio_dca(market, replace(BASE, weights={"SPY": 1.0}))
    qqq = run_portfolio_dca(market, BASE)
    bear_weeks = _bear_weeks(model, factors, labels)
    rows: list[dict[str, object]] = []
    for candidate, plan in plans(market, market.closes, bear_weeks).items():
        result = run_portfolio_dca(market, plan)
        gates = strict_spy_qqq_gates(result, spy, qqq)
        signal = candidate.split("_")[0]
        months = plan.monthly_weights or {}
        rows.append({
            "scenario": name, "seed": seed, "candidate": candidate,
            "xirr": result.xirr, "qqq_xirr": qqq.xirr, "vol": result.vol,
            "mdd": result.mdd, "cvar95": result.cvar95,
            "bear_month_share": float(np.mean([w != {"QQQ": 1.0} for w in months.values()]))
            if signal != "REF" else float("nan"),
            "filter_accuracy": float(np.mean(bear_weeks["filter"] == bear_weeks["oracle"])),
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
    frame["strong_qqq"] = frame["qqq_xirr"] > 0.15
    summary = frame.groupby("candidate").agg(
        strict=("strict", "mean"), beats_qqq=("beats_qqq", "mean"),
        vol_ok=("vol_ok", "mean"), mdd_ok=("mdd_ok", "mean"), cvar_ok=("cvar_ok", "mean"),
        bear_month_share=("bear_month_share", "mean"),
        filter_accuracy=("filter_accuracy", "mean"),
    )
    strong = frame[frame["strong_qqq"]].groupby("candidate")["strict"].mean()
    summary["strict_when_qqq_above_15pct"] = strong
    by_scenario = frame.pivot_table(index="candidate", columns="scenario", values="strict")
    summary.join(by_scenario).round(3).sort_values("strict", ascending=False).to_csv(
        out / "summary.csv",
    )


if __name__ == "__main__":
    main()
