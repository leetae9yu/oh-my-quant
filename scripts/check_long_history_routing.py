"""H4: long-history regime detector and all routers on 2000/2007 replay markets.

Usage: uv run python -m scripts.check_long_history_routing OUT_DIR
Detector factors (weekly sums, 1973+): CRSP cap-weighted market return,
Nasdaq minus market return, 3M bill and 10Y Treasury yield changes (FRB),
LBMA gold. Each January from 2000 a 4-state HMM is refit on all weeks before
that year; the forward filter reads the last complete week before each
funding. Roles use the same fixed rule as the short-history detector. The
short-history detector (refits from 2003, 1999+ factors) is rerun for
comparison. Routers: BASE, H1a, H1b, H2, H3a, COMBO, and H3b (BASE plus the
Nasdaq severe-breadth warning when that series is available). Writes
history.csv and signals.csv. Replay markets are the unchanged actual factor
paths; the detectors never see future weeks.
"""

import csv
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca, strict_spy_qqq_gates
from omq.models.factor_data import load_factor_history
from omq.models.factors import (
    HMM, WEEK, filter_probabilities, fit_factor_model, fit_hmm, stock_bond_eras, weekly,
)
from omq.models.synthetic_market import build_market
from omq.strategies.hedge_routing import fundings
from omq.strategies.model_candidates import qld_vol_target
from omq.strategies.regime_routing import (
    BULL, monthly_signal, regime_roles, route_by_era, stationary_bear_share,
)
from scripts.check_routing_hypotheses import BULLS, CASH, DEFENSIVE, VARIANTS
from scripts.check_scenarios import _fx_level

ROOT = Path(__file__).resolve().parents[1]
LAST = "2025-12-01"


def _refit(x: np.ndarray) -> HMM:
    scale = x.std(axis=0)
    fits = [fit_hmm(x / scale, 4, seed) for seed in range(2)]
    best = max(fits, key=lambda fit: fit.loglik)
    return HMM(
        best.start, best.transition, best.means * scale,
        best.covs * np.outer(scale, scale), best.loglik,
    )


def long_factors() -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Daily 1973+ detector factors with every column observed."""
    table = pd.read_parquet(ROOT / "data/raw/long_history.parquet").set_index("day")
    gold = pd.read_parquet(ROOT / "data/raw/lbma_gold_pm.parquet").set_index("date")["usd"]
    days = pd.DatetimeIndex(table.index)
    rates = table[["dtb3", "dgs10"]].astype(float).ffill() / 100
    gold_on = gold.reindex(gold.index.union(days)).ffill().reindex(days)
    market = np.log1p(table["market_ret"].astype(float).to_numpy())
    frame = np.column_stack([
        market,
        np.log1p(table["nasdaq_ret"].astype(float).to_numpy()) - market,
        rates["dtb3"].diff().to_numpy(),
        rates["dgs10"].diff().to_numpy(),
        np.log(gold_on.to_numpy(dtype=float)) - np.log(gold_on.shift(1).to_numpy(dtype=float)),
    ])
    keep = np.isfinite(frame).all(axis=1)
    return days[keep], frame[keep]


def bear_probability(
    days: pd.DatetimeIndex, daily: np.ndarray, first_refit: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Per funding month (2000-01..LAST): causal bear probability and threshold."""
    x = weekly(daily)
    week_end = pd.DatetimeIndex(days[WEEK - 1::WEEK][: len(x)])
    probability: dict[str, float] = {}
    threshold: dict[str, float] = {}
    models: dict[int, HMM] = {}
    for funding in fundings("2000-01-01", LAST):
        key = f"{funding:%Y-%m}"
        us_day = funding.tz_convert("America/New_York").tz_localize(None).normalize()
        known = int(week_end.searchsorted(us_day, side="left"))
        if funding.year < first_refit:
            probability[key], threshold[key] = 0.0, 1.0
            continue
        if funding.year not in models:
            cutoff = int(week_end.searchsorted(pd.Timestamp(f"{funding.year}-01-01"), side="left"))
            models[funding.year] = _refit(x[:cutoff])
        hmm = models[funding.year]
        roles = regime_roles(hmm)
        probability[key] = float(filter_probabilities(x[:known], hmm)[-1, roles != BULL].sum())
        threshold[key] = stationary_bear_share(hmm)
    return probability, threshold


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    history = load_factor_history(ROOT)
    model = fit_factor_model(history.daily, history.yields, states=4)
    long_days, long_daily = long_factors()
    cache = out / "detectors.pkl"
    if cache.exists():
        with cache.open("rb") as handle:
            detectors = pickle.load(handle)
    else:
        detectors = {
            "long": bear_probability(long_days, long_daily, 2000),
            "short": bear_probability(history.days, history.daily, 2003),
        }
        with cache.open("wb") as handle:
            pickle.dump(detectors, handle)
    breadth_path = ROOT / "data/raw/nasdaq_severe_breadth.parquet"
    breadth = (
        pd.read_parquet(breadth_path).set_index("month")["warning"].astype(bool).to_dict()
        if breadth_path.exists() else None
    )
    months = list(detectors["long"][0])
    era_weeks = stock_bond_eras(weekly(history.daily)).astype(bool)
    signals = pd.DataFrame({"month": months})
    for name, (probability, threshold) in detectors.items():
        signals[f"{name}_prob"] = [round(probability[m], 4) for m in months]
        signals[f"{name}_threshold"] = [round(threshold[m], 4) for m in months]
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
        base = PortfolioPlan({"QQQ": 1.0}, first, LAST, transaction_cost=0.001, fx_spread=0.001)
        spy = run_portfolio_dca(market, replace(base, weights={"SPY": 1.0}))
        qqq = run_portfolio_dca(market, base)
        qld12 = qld_vol_target(market, first, LAST, 0.12, 0.50)
        plans: dict[str, PortfolioPlan] = {
            "REF_QLD12_band10": replace(
                base, weights=qld12[first[:7]], monthly_weights=qld12,
                rebalance="sell_rebalance", sell_band=0.10,
            ),
        }
        era_all = monthly_signal(kst_closes(history.days), era_weeks, "2000-01-01", LAST)
        cohort_months = [m for m in months if m >= first[:7]]
        era = {m: era_all[m] for m in cohort_months}
        for detector, (probability, threshold) in detectors.items():
            plain = {m: probability[m] > 0.5 for m in cohort_months}
            early = {m: probability[m] > threshold[m] for m in cohort_months}
            variants = dict(VARIANTS)
            if breadth is not None:
                variants["H3b_breadth"] = ("QQQ100", False, False)
            for name, (bull, use_era, use_early) in variants.items():
                signal = early if use_early else plain
                if name == "H3b_breadth" and breadth is not None:
                    signal = {m: plain[m] or bool(breadth.get(m, False)) for m in cohort_months}
                era_flags = era if use_era else {m: False for m in cohort_months}
                schedule = route_by_era(signal, era_flags, BULLS[bull], DEFENSIVE, CASH)
                plans[f"{detector}_{name}"] = replace(
                    base, weights=schedule[first[:7]], monthly_weights=schedule,
                    rebalance="sell_rebalance", sell_band=0.10, harvest_exemption=True,
                )
                if cohort == "estimated_2000":
                    signals[f"{detector}_{name}"] = [int(signal[m]) for m in months]
        for name, plan in plans.items():
            result = run_portfolio_dca(market, plan)
            gates = strict_spy_qqq_gates(result, spy, qqq)
            schedule = plan.monthly_weights or {}
            bear_share = float(np.mean([w in (DEFENSIVE, CASH) for w in schedule.values()]))
            rows.append([
                cohort, name, f"{result.xirr:.5f}", f"{qqq.xirr:.5f}", f"{result.vol:.5f}",
                f"{spy.vol:.5f}", f"{result.mdd:.5f}", f"{spy.mdd:.5f}",
                f"{result.cvar95:.5f}", f"{spy.cvar95:.5f}", *gates, all(gates),
                f"{bear_share:.3f}",
            ])
    signals.to_csv(out / "signals.csv", index=False)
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
