"""Independently verify published gates, bootstrap arithmetic and data coverage."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/risk_lab"
LOCAL = ROOT / "data/processed/risk_lab"


def main() -> None:
    evidence = pd.read_csv(OUT / "primary_inference.csv", float_precision="round_trip")
    changes = pd.read_csv(LOCAL / "primary_monthly_improvements.csv", index_col="month", float_precision="round_trip")
    if changes.shape != (312, 57) or len(evidence) != 171:
        raise RuntimeError("Primary family or sensitivity dimensions differ from the contract")
    verified = 0
    for block in (6, 12, 24):
        rng = np.random.default_rng(20261004)
        draws = np.empty((2000, 312), dtype=np.int64)
        for draw in range(2000):
            starts = rng.integers(0, 312, size=(312 + block - 1) // block)
            draws[draw] = np.concatenate([np.arange(start, start + block) % 312 for start in starts])[:312]
        rows = evidence.loc[evidence.block_months.eq(block)].set_index("comparison")
        adjusted: dict[str, float] = {}
        running = 0.0
        ordered = rows.p_value.sort_values()
        for rank, (name, value) in enumerate(ordered.items()):
            running = max(running, min(1.0, (57 - rank) * float(value)))
            adjusted[str(name)] = running
        for name in changes.columns:
            data = changes[name].to_numpy(dtype=float)
            finite = np.isfinite(data)
            expected_count = 211 if name in ("F1", "F2") else 312
            if int(finite.sum()) != expected_count:
                raise RuntimeError(f"{name}: incorrect evaluation coverage")
            if name in ("F1", "F2") and finite[:101].any():
                raise RuntimeError(f"{name}: pre-evaluation values were fabricated")
            mean = float(data[finite].mean())
            draws_mean = np.nanmean(data[draws], axis=1)
            p_value = (1 + np.count_nonzero(draws_mean >= 2 * mean)) / 2001
            interval = np.quantile(draws_mean, [0.025, 0.975])
            row = rows.loc[name]
            actual = np.array([row.difference, row.low, row.high, row.p_value, row.p_holm])
            expected = np.array([mean, interval[0], interval[1], p_value, adjusted[name]])
            if not np.allclose(actual, expected, rtol=0, atol=1e-12):
                raise RuntimeError(f"{name} block {block}: independent inference mismatch")
            verdict = mean > 0 and adjusted[name] < 0.05
            if bool(row.statistical_improvement) != verdict:
                raise RuntimeError(f"{name}: incorrect adjusted improvement flag")
            verified += 1
    replay_counts: dict[str, int] = {}
    for prefix, expected_count in (("native", 12000), ("retail", 665)):
        full = pd.read_csv(OUT / f"{prefix}_full_period.csv")
        rolling = pd.read_csv(OUT / f"{prefix}_rolling_windows.csv")
        table = pd.concat([full, rolling], ignore_index=True)
        if len(table) != expected_count or not table.status.eq("complete").all():
            raise RuntimeError(f"{prefix}: missing or failed registered replays")
        strict = (
            table.xirr.gt(table.qqq_xirr) & table.vol.lt(table.spy_vol)
            & table.mdd.gt(table.spy_mdd) & table.cvar95.gt(table.spy_cvar95)
        )
        if not strict.equals(table.strict):
            raise RuntimeError(f"{prefix}: investor-gate mismatch")
        replay_counts[prefix] = len(table)
    equity = pd.read_csv(OUT / "equity_risk_monthly_metrics.csv")
    primary_equity = equity.loc[equity.model_family.eq("hgb_poisson")]
    for _, group in primary_equity.groupby("target_month"):
        if len(group) != 4 or group.observations.nunique() != 1:
            raise RuntimeError("Equity primary feature contrasts do not share their scored rows")
    audit = pd.read_csv(OUT / "equity_risk_annual_fit_audit.csv")
    if len(audit) != 26 or not (
        pd.to_datetime(audit.train_max_target_month) < pd.to_datetime(audit.train_cutoff)
    ).all():
        raise RuntimeError("Equity annual label maturity failed")
    with duckdb.connect() as connection:
        connection.execute("SET threads=1")
        connection.execute("SET memory_limit='128MiB'")
        counts = connection.execute(
            "SELECT count(*),count(y) FROM read_parquet(?)",
            [str(LOCAL / "forecast_records.parquet")],
        ).fetchone()
    if counts is None or counts != (1255680, 1253568):
        raise RuntimeError(f"Unexpected scalar forecast/label counts: {counts}")
    payload = {
        "verified_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "independent_bootstrap_and_holm_rows": verified,
        "registered_family": 57, "calendar_months": 312, "retail_observed_months": 211,
        "replay_counts": replay_counts, "execution_failures": 0,
        "investor_gate_checks": sum(replay_counts.values()),
        "equity_primary_months": int(primary_equity.target_month.nunique()),
        "annual_causal_cutoffs": len(audit),
        "scalar_forecasts": counts[0], "scored_scalar_labels": counts[1],
        "unscored_immature_labels": counts[0] - counts[1],
    }
    (OUT / "verification_audit.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"RISK VERIFICATION COMPLETE inference_rows={verified} account_gates={sum(replay_counts.values())}", flush=True)


if __name__ == "__main__":
    main()
