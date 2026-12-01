"""Post-result shrinkage audit fixed in matched_control_addendum.md.

Usage: uv run python -m scripts.check_uniform_control
Preserves the original B0/B1 schedules and result files.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import run_portfolio_dca
from omq.research.conditional_inputs import execution_markets, holding_panel, learning_daily
from omq.research.conditional_moments import conditional_moments, matured_window, unconditional_moments
from omq.strategies.conditional_allocator import ASSETS, AllocationProblem, bil_target, optimize
from scripts.run_regime_mapping import Accounting, Job, Scalar, evaluation_windows, judge, plan_for

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/conditional_policy"
OUT = ROOT / "research/conditional_policy"
STARTS = {"estimated_2000": "2000-01-01", "actual_2007": "2007-06-01"}
KEYS = ["cohort", "horizon", "first", "last", "accounting"]
METRICS = ["xirr", "vol", "mdd", "cvar95"]


def prepare_uniform() -> None:
    """Use the exact conditional estimator, replacing all regime information by 1/4."""
    panel = holding_panel(learning_daily())
    probabilities = pd.DataFrame(0.25, index=panel.returns.index, columns=range(4))
    positions = panel.returns.columns.get_indexer(pd.Index(ASSETS))
    previous = bil_target()
    schedule: dict[str, dict[str, float]] = {}
    for row, funding in enumerate(panel.funding):
        month = str(panel.returns.index[row])
        if month < "2000-01":
            continue
        history = matured_window(panel, probabilities, funding)
        baseline = unconditional_moments(history.returns)
        moments = conditional_moments(history, np.full(4, 0.25), baseline).mixture
        result = optimize(AllocationProblem(
            moments.mean[positions], moments.covariance[np.ix_(positions, positions)],
            0.9 * float(history.returns["SPY"].std(ddof=1)), previous, month >= "2006-07",
        ))
        schedule[month] = result.as_weights()
        previous = result.weights
    _ = (LOCAL / "b_uniform_schedule.json").write_text(
        json.dumps({"B2_uniform": schedule}, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def _run(job: Job) -> dict[str, Scalar]:
    with (LOCAL / "b_uniform_schedule.json").open() as handle:
        schedules: dict[str, dict[str, dict[str, float]]] = json.load(handle)
    result = run_portfolio_dca(
        execution_markets()[job.cohort], plan_for(job, schedules["B2_uniform"]),
    )
    return {
        "cohort": job.cohort, "candidate": job.candidate, "horizon": job.window.horizon,
        "first": job.window.first, "last": job.window.last, "accounting": job.accounting.value,
        "xirr": result.xirr, "vol": result.vol, "mdd": result.mdd, "cvar95": result.cvar95,
        "terminal_krw": result.terminal_krw, "sale_krw": result.rebalance_sale_proceeds_krw,
        "capital_tax_krw": result.capital_gains_tax_krw,
    }


def main() -> None:
    prepare_uniform()
    jobs: list[Job] = []
    for cohort, first in STARTS.items():
        windows = evaluation_windows(first)
        jobs.extend(Job(cohort, "B2_uniform", window) for window in windows)
        jobs.extend(Job(cohort, "B2_uniform", windows[0], mode)
                    for mode in (Accounting.GROSS, Accounting.COSTED))
    rows: list[dict[str, Scalar]] = []
    print(f"UNIFORM jobs={len(jobs)}", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, result in enumerate(pool.map(_run, jobs)):
            rows.append(result)
            if i % 100 == 0:
                print(f"UNIFORM completed={i+1}/{len(jobs)}", flush=True)
    original = pd.concat([
        pd.read_csv(OUT / "full_period.csv"), pd.read_csv(OUT / "rolling_windows.csv"),
    ], ignore_index=True)
    benchmarks = original.loc[original.candidate.isin(["SPY", "QQQ"]), KEYS + ["candidate"] + METRICS]
    evaluated = judge(pd.concat([benchmarks, pd.DataFrame(rows)], ignore_index=True))
    control = evaluated.loc[evaluated.candidate == "B2_uniform"]
    control.loc[control.horizon == "full"].to_csv(OUT / "matched_control_full.csv", index=False)
    rolling = control.loc[control.horizon != "full"]
    rolling.to_csv(OUT / "matched_control_rolling.csv", index=False)
    rolling.groupby(["cohort", "horizon"]).agg(
        windows=("strict", "size"), strict_count=("strict", "sum"),
        median_xirr_gap_pp=("xirr_gap_pp", "median"),
    ).reset_index().to_csv(OUT / "matched_control_summary.csv", index=False)
    conditional = original.loc[original.candidate == "B1_conditional", KEYS + METRICS]
    comparison = conditional.merge(control[KEYS + METRICS], on=KEYS, suffixes=("_conditional", "_uniform"),
                                   validate="one_to_one")
    for metric in METRICS:
        comparison[f"{metric}_difference_pp"] = 100 * (
            comparison[f"{metric}_conditional"] - comparison[f"{metric}_uniform"]
        )
    comparison["higher_xirr"] = comparison.xirr_difference_pp > 0
    comparison["risk_not_worse"] = (
        (comparison.vol_difference_pp <= 0) & (comparison.mdd_difference_pp >= 0)
        & (comparison.cvar95_difference_pp >= 0)
    )
    comparison["dominates"] = comparison.higher_xirr & comparison.risk_not_worse
    comparison.to_csv(OUT / "matched_comparison.csv", index=False)
    print(comparison.loc[(comparison.horizon == "full") & (comparison.accounting == "taxed")].to_string(index=False))
    print("UNIFORM CONTROL COMPLETE", flush=True)


if __name__ == "__main__":
    main()
