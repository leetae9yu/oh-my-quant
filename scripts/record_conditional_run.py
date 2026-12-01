"""Audit completed aggregates and record reproducible input/source fingerprints."""

import hashlib
import json
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/conditional_policy"
OUT = ROOT / "research/conditional_policy"


def main() -> None:
    full = pd.read_csv(OUT / "full_period.csv")
    rolling = pd.read_csv(OUT / "rolling_windows.csv")
    all_rows = pd.concat([full, rolling], ignore_index=True)
    recomputed = ((all_rows.xirr > all_rows.qqq_xirr) & (all_rows.vol < all_rows.spy_vol)
                  & (all_rows.mdd > all_rows.spy_mdd) & (all_rows.cvar95 > all_rows.spy_cvar95))
    mismatches = int((recomputed != all_rows["strict"]).sum())
    finite = bool(np.isfinite(all_rows[["xirr", "vol", "mdd", "cvar95"]].to_numpy()).all())
    if mismatches or not finite:
        raise ValueError("Stored result gates or numerical outputs fail independent audit")
    previous = pd.read_csv(ROOT / "research/regime_mapping/full_period.csv")
    benchmarks = full.loc[full.candidate.isin(["SPY", "QQQ"])].merge(
        previous, on=["cohort", "candidate", "accounting"], suffixes=("_new", "_old"),
        validate="one_to_one",
    )
    benchmark_error = max(
        float((benchmarks[f"{metric}_new"] - benchmarks[f"{metric}_old"]).abs().max())
        for metric in ("xirr", "vol", "mdd", "cvar95")
    )
    if len(benchmarks) != 12 or benchmark_error > 1e-7:
        raise ValueError("Common-engine benchmark changed beyond stored CSV rounding")
    with (LOCAL / "b_schedules.json").open() as handle:
        schedules = json.load(handle)
    invalid_prelisting = sum(
        weights.get("QLD", 0.0) != 0 for schedule in schedules.values()
        for month, weights in schedule.items() if month < "2006-07"
    )
    if invalid_prelisting:
        raise ValueError("QLD has a pre-listing allocation")
    diagnostics = pd.read_parquet(LOCAL / "b_monthly_diagnostics.parquet")
    variance_excess = diagnostics.risk_forecast**2 - diagnostics.risk_cap**2
    if (variance_excess > 1e-7).any() or not diagnostics.converged.all():
        raise ValueError("Allocator feasibility or convergence failed")
    inputs = [
        ROOT / f"data/raw/{name}.parquet" for name in (
            "long_history", "treasury_yields", "lbma_gold_pm", "crsp_etf_daily",
            "crsp_etf_distributions", "crsp_qld_daily", "crsp_qld_distributions",
            "fx_gbp_daily", "frb_rates_monthly", "bls_cpi_u",
        )
    ] + [
        ROOT / "data/processed/returns_usd.parquet",
        ROOT / "data/processed/valuation/aggregate_month.parquet",
        ROOT / "data/processed/valuation/spx_index_month.parquet",
        ROOT / "uv.lock", OUT / "README.md",
    ]
    source_names = (
        "conditional_inputs", "conditional_evaluation", "conditional_moments",
        "constrained_valuation", "joint_crash", "joint_design",
    )
    inputs.extend(ROOT / f"src/omq/research/{name}.py" for name in source_names)
    inputs.extend(sorted((ROOT / "src/omq/engine").glob("*.py")))
    inputs.extend([
        ROOT / "src/omq/strategies/conditional_allocator.py",
        ROOT / "src/omq/data/panel.py", ROOT / "src/omq/strategies/hedge_routing.py",
    ])
    record = {
        "recorded_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "preregistration_commit": "77c185c",
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
        "full_rows": len(full), "rolling_rows": len(rolling), "gate_mismatches": mismatches,
        "all_metrics_finite": finite, "benchmark_max_difference": benchmark_error,
        "prelisting_qld_allocations": invalid_prelisting,
        "optimizer_rows": len(diagnostics),
        "max_forecast_variance_excess": float(variance_excess.max()),
        "output_fingerprints": {
            name: hashlib.sha256((LOCAL / name).read_bytes()).hexdigest()
            for name in ("a_forecasts.parquet", "c_forecasts.parquet", "b_schedules.json")
        },
        "fingerprints": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in inputs
        },
    }
    _ = (OUT / "run_manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print({key: value for key, value in record.items() if key != "fingerprints"})


if __name__ == "__main__":
    main()
