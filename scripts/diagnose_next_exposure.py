"""Preserve actual invested weights and describe every sign-defined rebound month."""

from dataclasses import replace

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import run_portfolio_dca
from omq.research.conditional_inputs import execution_markets, learning_daily
from omq.research.next_replay import LOCAL, load_schedules
from scripts.run_next_experiments import OUT, STARTS
from scripts.run_regime_mapping import Job, Window, plan_for


def rebound_diagnostics(exposure: pd.Series, qqq_monthly: pd.Series) -> pd.DataFrame:
    """Report time to fixed 0.8 exposure within each positive month after a negative one."""
    months = pd.DatetimeIndex(exposure.index).tz_convert("America/New_York").tz_localize(None).to_period("M")
    rebounds = qqq_monthly.loc[(qqq_monthly > 0) & (qqq_monthly.shift(1) < 0)]
    rows: list[dict[str, str | float | int | bool]] = []
    for month, market_return in rebounds.items():
        values = exposure.loc[months == month].to_numpy(dtype=float)
        if not len(values):
            continue
        reached = np.flatnonzero(values >= 0.8)
        rows.append({
            "month": str(month), "qqq_return": float(market_return),
            "mean_equity_exposure": float(values.mean()),
            "below_training_exposure": bool(values.mean() < 0.8),
            "reached_0_8": bool(len(reached)),
            "sessions_to_0_8": int(reached[0]) if len(reached) else -1,
            "sessions_observed": len(values),
        })
    return pd.DataFrame(rows)


def main() -> None:
    schedules = load_schedules(LOCAL)
    daily = learning_daily().returns["QQQ"]
    us_months = pd.DatetimeIndex(daily.index).tz_convert("America/New_York").tz_localize(None).to_period("M")
    qqq_monthly = (1 + daily).groupby(us_months).prod() - 1
    full = pd.read_csv(OUT / "full_period.csv")
    traces: list[pd.DataFrame] = []
    rebound_rows: list[pd.DataFrame] = []
    for cohort, first in STARTS.items():
        for name in ("V0", "V1", "V2"):
            job = Job(cohort, name, Window("full", first, "2025-12-01"))
            result = run_portfolio_dca(
                execution_markets()[cohort], replace(plan_for(job, schedules[name]), record_weights=True),
            )
            old = full.loc[(full.cohort == cohort) & (full.candidate == name) & (full.accounting == "taxed")].iloc[0]
            if abs(result.xirr - float(old.xirr)) > 1e-12 or result.daily_weights is None:
                raise RuntimeError("Exposure-only replay changed economics")
            weights = result.daily_weights
            exposure = weights["QQQ"] + 2 * weights["QLD"]
            trace = weights.copy()
            trace["equity_exposure"] = exposure
            trace["cohort"], trace["candidate"] = cohort, name
            months = pd.DatetimeIndex(trace.index).tz_convert("America/New_York").tz_localize(None).to_period("M")
            trace["target_exposure"] = [
                schedules[name][str(month)].get("QQQ", 0) + 2 * schedules[name][str(month)].get("QLD", 0)
                for month in months
            ]
            trace.index.name = "close_at_kst"
            traces.append(trace.reset_index())
            rebounded = rebound_diagnostics(exposure, qqq_monthly)
            rebounded["cohort"], rebounded["candidate"] = cohort, name
            rebound_rows.append(rebounded)
    pd.concat(traces, ignore_index=True).to_parquet(LOCAL / "h3_realized_exposure.parquet", index=False)
    rebound = pd.concat(rebound_rows, ignore_index=True)
    rebound.to_parquet(LOCAL / "rebound_reentry.parquet", index=False)
    rebound["observed_delay"] = rebound.sessions_to_0_8.where(rebound.reached_0_8)
    rebound.groupby(["cohort", "candidate"]).agg(
        rebound_months=("month", "size"),
        mean_rebound_exposure=("mean_equity_exposure", "mean"),
        below_0_8_months=("below_training_exposure", "sum"),
        reached_0_8_months=("reached_0_8", "sum"),
        median_sessions_to_0_8_when_reached=("observed_delay", "median"),
    ).reset_index().to_csv(OUT / "rebound_summary.csv", index=False)
    targets = pd.read_parquet(LOCAL / "h3_diagnostics.parquet")
    targets.groupby("policy").agg(
        months=("month", "size"), mean_target_exposure=("target_exposure", "mean"),
        cap_months=("at_cap", "sum"),
    ).reset_index().to_csv(OUT / "target_exposure_summary.csv", index=False)
    print("NEXT EXPOSURE DIAGNOSTICS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
