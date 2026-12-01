"""Replay history through the synthetic market, then run named scenarios.

Usage: uv run python -m scripts.check_scenarios OUT_DIR [PATHS]
replay.csv compares the synthetic market fed with actual factor history to
the real-ETF engine for single-asset DCA (a mapping-error check).
scenarios.csv gives, per scenario and asset, the distribution of after-tax
KRW XIRR, vol, MDD and CVaR95 of a 20-year 500k KRW monthly DCA.
"""

import csv
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioPlan, run_portfolio_dca
from omq.models.factor_data import load_factor_history
from omq.models.factors import FactorModel, fit_factor_model
from omq.models.scenarios import Segment, compose
from omq.models.synthetic_market import build_market

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ("SPY", "QQQ", "TLT", "GLD", "BIL", "QLD")
YEARS = 20
WEEKS = YEARS * 52 + 8
SCENARIOS: dict[str, list[Segment]] = {
    "random": [Segment(weeks=WEEKS)],
    "tech_crash_first": [Segment(history=("2000-01-03", "2002-12-31")), Segment(weeks=WEEKS - 156)],
    "gfc_first": [Segment(history=("2007-10-01", "2009-03-31")), Segment(weeks=WEEKS - 78)],
    "stock_bond_era": [Segment(weeks=WEEKS, era=1)],
    "rate_shock_2022_first": [
        Segment(history=("2021-11-19", "2022-10-14")), Segment(weeks=WEEKS - 47),
    ],
    "calm_then_crisis": [Segment(weeks=WEEKS - 104, regime=0), Segment(weeks=104, regime=3)],
}


def _fx_level(when: str) -> float:
    fx = pd.read_parquet(ROOT / "data/processed/usdkrw.parquet")["usdkrw"]
    return float(fx.iloc[fx.index.searchsorted(pd.Timestamp(when, tz="Asia/Seoul"))])


def _plan(asset: str, first: str, last: str) -> PortfolioPlan:
    return PortfolioPlan(
        {asset: 1.0}, first, last, transaction_cost=0.001, fx_spread=0.001,
    )


def _replay(model: FactorModel, out: Path) -> None:
    from scripts.run_portfolio_backtests import MARKETS
    from scripts.run_taxed_dotcom_benchmarks import market as estimated

    history = load_factor_history(ROOT)
    with (out / "replay.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("cohort", "asset", "metric", "synthetic", "real", "difference"))
        for cohort, first, start, real in (
            ("estimated_2000", "2000-01-01", "1999-11-01", estimated),
            ("actual_2007", "2007-06-01", "2007-05-01", MARKETS["after_tax_real_etf"]),
        ):
            i = int(history.days.searchsorted(pd.Timestamp(start)))
            market = build_market(
                model, history.daily[i + 1:], history.yields[i], _fx_level(start), "",
                calendar=history.days[i:],
            )
            for asset in ASSETS:
                plan = _plan(asset, first, "2025-12-01")
                synthetic = run_portfolio_dca(market, plan)
                actual = run_portfolio_dca(real, plan) if asset != "QLD" else None
                for metric in ("xirr", "vol", "mdd", "cvar95"):
                    value = float(getattr(synthetic, metric))
                    ref = float(getattr(actual, metric)) if actual is not None else float("nan")
                    writer.writerow((
                        cohort, asset, metric, f"{value:.5f}", f"{ref:.5f}", f"{value - ref:.5f}",
                    ))


def _path(job: tuple[str, int]) -> list[tuple[str, int, str, float, float, float, float]]:
    name, seed = job
    with (Path("/tmp") / "omq_scenario_model.pkl").open("rb") as handle:
        model, days, start_yields, start_fx = pickle.load(handle)
    rng = np.random.default_rng(seed)
    factors = compose(model, days, SCENARIOS[name], rng)
    calendar = pd.bdate_range("2030-01-01", periods=len(factors) + 1)
    market = build_market(model, factors, start_yields, start_fx, "", calendar=calendar)
    last = f"{2030 + YEARS - 1}-12-01"
    rows = []
    for asset in ASSETS:
        result = run_portfolio_dca(market, _plan(asset, "2030-02-01", last))
        rows.append((name, seed, asset, result.xirr, result.vol, result.mdd, result.cvar95))
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    paths = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    out.mkdir(parents=True, exist_ok=True)
    history = load_factor_history(ROOT)
    model = fit_factor_model(history.daily, history.yields, states=4)
    _replay(model, out)
    start = np.array([model.theta[0], model.theta[1]])
    with (Path("/tmp") / "omq_scenario_model.pkl").open("wb") as handle:
        pickle.dump((model, history.days, start, _fx_level("2025-12-01")), handle)
    jobs = [(name, seed) for name in SCENARIOS for seed in range(paths)]
    # Two workers keep the shared 4-core host below the user's 95% CPU cap.
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for chunk in pool.map(_path, jobs, chunksize=8) for row in chunk]
    frame = pd.DataFrame(rows, columns=["scenario", "seed", "asset", "xirr", "vol", "mdd", "cvar95"])
    frame.to_csv(out / "scenario_paths.csv", index=False)
    records = []
    for (name, asset), group in frame.groupby(["scenario", "asset"], sort=False):
        record: dict[str, object] = {"scenario": name, "asset": asset}
        for metric in ("xirr", "vol", "mdd", "cvar95"):
            values = group[metric].to_numpy(dtype=float)
            for q in (5, 50, 95):
                record[f"{metric}_p{q:02d}"] = round(float(np.percentile(values, q)), 5)
        records.append(record)
    pd.DataFrame(records).to_csv(out / "scenarios.csv", index=False)


if __name__ == "__main__":
    main()
