"""Historical regime routing with expanding-window HMM refits (no lookahead).

Usage: uv run python -m scripts.check_regime_routing_history OUT_DIR
Each January from 2003, a 4-state HMM is refit on all complete factor weeks
before that year; its forward filter then runs over every week to date, and
that year's funding months read the filtered bear probability (> 0.5) of the
last complete week before funding. Before the first refit months are bull
(QQQ100). The simulation's routers run on replay markets for the 2000 and
2007 cohorts. Writes history.csv and signal.csv (monthly bear flags).
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import (
    PortfolioMarket, PortfolioPlan, run_portfolio_dca, strict_spy_qqq_gates,
)
from omq.models.factor_data import load_factor_history
from omq.models.factors import HMM, WEEK, filter_probabilities, fit_factor_model, fit_hmm, weekly
from omq.models.synthetic_market import build_market
from omq.strategies.hedge_routing import fundings
from omq.strategies.model_candidates import qld_vol_target
from omq.strategies.regime_routing import BULL, regime_roles, route
from scripts.check_regime_routing import DEFENSIVE
from scripts.check_scenarios import _fx_level

ROOT = Path(__file__).resolve().parents[1]
FIRST_REFIT = 2003
LAST = "2025-12-01"


def _refit(x: np.ndarray) -> HMM:
    scale = x.std(axis=0)
    fits = [fit_hmm(x / scale, 4, seed) for seed in range(2)]
    best = max(fits, key=lambda fit: fit.loglik)
    return HMM(
        best.start, best.transition, best.means * scale,
        best.covs * np.outer(scale, scale), best.loglik,
    )


def causal_bear_months(
    days: pd.DatetimeIndex, daily: np.ndarray, first: str, last: str,
) -> dict[str, bool]:
    """Monthly bear flags from annually refit, forward-filtered HMMs."""
    x = weekly(daily)
    week_end = pd.DatetimeIndex(days[WEEK - 1::WEEK][: len(x)])
    signal: dict[str, bool] = {}
    models: dict[int, HMM] = {}
    for funding in fundings(first, last):
        us_day = funding.tz_convert("America/New_York").tz_localize(None).normalize()
        known = int(week_end.searchsorted(us_day, side="left"))
        if funding.year < FIRST_REFIT or known < 1:
            signal[f"{funding:%Y-%m}"] = False
            continue
        if funding.year not in models:
            cutoff = int(week_end.searchsorted(pd.Timestamp(f"{funding.year}-01-01"), side="left"))
            models[funding.year] = _refit(x[:cutoff])
        hmm = models[funding.year]
        probs = filter_probabilities(x[:known], hmm)
        signal[f"{funding:%Y-%m}"] = bool(probs[-1, regime_roles(hmm) != BULL].sum() > 0.5)
    return signal


def _plans(market: PortfolioMarket, first: str, bear: dict[str, bool]) -> dict[str, PortfolioPlan]:
    base = PortfolioPlan({"QQQ": 1.0}, first, LAST, transaction_cost=0.001, fx_spread=0.001)
    qld8 = qld_vol_target(market, first, LAST, 0.08, 0.35)
    qld12 = qld_vol_target(market, first, LAST, 0.12, 0.50)
    out: dict[str, PortfolioPlan] = {
        "SPY100": replace(base, weights={"SPY": 1.0}), "QQQ100": base,
        "REF_QLD12_band10": replace(
            base, weights=qld12[first[:7]], monthly_weights=qld12,
            rebalance="sell_rebalance", sell_band=0.10,
        ),
    }
    for name, target in (("DEF", {m: DEFENSIVE for m in bear}), ("QLD8", qld8)):
        schedule = route(bear, {"QQQ": 1.0}, target)
        plan = replace(
            base, weights=schedule[first[:7]], monthly_weights=schedule, harvest_exemption=True,
        )
        out[f"causal_{name}_buyonly"] = plan
        out[f"causal_{name}_band10"] = replace(plan, rebalance="sell_rebalance", sell_band=0.10)
    return out


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    history = load_factor_history(ROOT)
    model = fit_factor_model(history.daily, history.yields, states=4)
    bear = causal_bear_months(history.days, history.daily, "2000-01-01", LAST)
    pd.DataFrame(list(bear.items()), columns=["month", "bear"]).to_csv(out / "signal.csv", index=False)
    rows: list[list[object]] = []
    for cohort, first, start in (
        ("estimated_2000", "2000-01-01", "1999-11-01"),
        ("actual_2007", "2007-06-01", "2007-05-01"),
    ):
        i = int(history.days.searchsorted(pd.Timestamp(start)))
        market = build_market(
            model, history.daily[i + 1:], history.yields[i], _fx_level(start), "",
            calendar=history.days[i:],
        )
        cohort_bear = {m: v for m, v in bear.items() if m >= first[:7]}
        results = {name: run_portfolio_dca(market, plan) for name, plan in _plans(market, first, cohort_bear).items()}
        spy, qqq = results["SPY100"], results["QQQ100"]
        for name, result in results.items():
            gates = strict_spy_qqq_gates(result, spy, qqq)
            rows.append([
                cohort, name, f"{result.xirr:.5f}", f"{qqq.xirr:.5f}", f"{result.vol:.5f}",
                f"{spy.vol:.5f}", f"{result.mdd:.5f}", f"{spy.mdd:.5f}",
                f"{result.cvar95:.5f}", f"{spy.cvar95:.5f}", *gates, all(gates),
                f"{np.mean(list(cohort_bear.values())):.3f}",
            ])
    with (out / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "cohort", "candidate", "xirr", "qqq_xirr", "vol", "spy_vol", "mdd", "spy_mdd",
            "cvar95", "spy_cvar95", "beats_qqq", "vol_ok", "mdd_ok", "cvar_ok", "strict",
            "bear_month_share",
        ))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
