"""Independently audit economic gates and the fixed three-policy statistical family."""

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
from typing import Final, override
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from omq.research.next_evaluation import ECONOMIC_PAIRS, PRIMARY_PAIRS, adjust_primary, return_evidence
from omq.research.next_replay import LOCAL, ROOT, ReplayOutput, load_schedules
from scripts.run_next_experiments import OUT, fingerprint

METRICS: Final = ("xirr", "vol", "mdd", "cvar95")
KEYS: Final = ["cohort", "horizon", "first", "last", "accounting"]


@dataclass(frozen=True, slots=True)
class AuditFailure(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def economic_comparisons(full: pd.DataFrame) -> pd.DataFrame:
    """Never offset a risk failure with a return improvement or another risk gain."""
    taxed = full.loc[full.accounting == "taxed"]
    rows: list[dict[str, str | float | bool]] = []
    for family, treatment, control in ECONOMIC_PAIRS:
        for cohort in ("estimated_2000", "actual_2007"):
            a = taxed.loc[(taxed.candidate == treatment) & (taxed.cohort == cohort)].iloc[0]
            b = taxed.loc[(taxed.candidate == control) & (taxed.cohort == cohort)].iloc[0]
            differences = {metric: float(a[metric] - b[metric]) for metric in METRICS}
            risk_ok = differences["vol"] <= 0 and differences["mdd"] >= 0 and differences["cvar95"] >= 0
            rows.append({
                "family": family, "cohort": cohort, "treatment": treatment, "control": control,
                **{f"{metric}_difference_pp": 100 * difference for metric, difference in differences.items()},
                "higher_xirr": differences["xirr"] > 0, "risk_not_worse": risk_ok,
                "dominates": differences["xirr"] > 0 and risk_ok,
            })
    return pd.DataFrame(rows)


def audit_preparations() -> None:
    """Check common samples, causal signals, optimization and frozen calibration."""
    _ = load_schedules(LOCAL)
    h1 = pd.read_parquet(LOCAL / "h1_diagnostics.parquet")
    h2 = pd.read_parquet(LOCAL / "h2_diagnostics.parquet")
    h3 = pd.read_parquet(LOCAL / "h3_diagnostics.parquet")
    if (len(h1), len(h2), len(h3)) != (1248, 624, 936):
        raise AuditFailure("Incomplete preparation diagnostics")
    for diagnostics in (h1, h2):
        excess = diagnostics.risk_forecast**2 - diagnostics.risk_cap**2
        if (excess > 1e-7).any():
            raise AuditFailure("Optimizer violated its original feasibility tolerance")
    if not h1.converged.all() or not h2.status.eq("complete").all():
        raise AuditFailure("A policy preparation did not converge")
    if not h2.common_observations.eq(120).all() or not (h2.maturity_margin_seconds > 0).all():
        raise AuditFailure("H2 has immature or insufficient training labels")
    for column in ("mean_usd_sha256", "common_label_index_sha256"):
        if not h2.groupby("month")[column].nunique().eq(1).all():
            raise AuditFailure(f"H2 comparisons do not share {column}")
    if not (h3.last_signal_close_kst < h3.funding_at_kst).all():
        raise AuditFailure("H3 reads an unavailable close")
    if not (pd.PeriodIndex(h3.sample_month, freq="M") == pd.PeriodIndex(h3.month, freq="M") - 1).all():
        raise AuditFailure("H3 does not use the prior US calendar month")
    with (LOCAL / "h3_provenance.json").open() as handle:
        provenance = json.load(handle)
    if provenance["training_signals"] != 180 or any(
        abs(item["training_mean_after_clipping"] - 0.8) > 1e-12
        for item in provenance["calibrations"].values()
    ):
        raise AuditFailure("H3 frozen clipped training exposure differs from 0.8")
    print("NEXT PREPARATION AUDIT COMPLETE: nine schedules, 2808 diagnostic rows", flush=True)


def main() -> None:
    audit_preparations()
    if sys.argv[1:] == ["--prepare-only"]:
        return
    if sys.argv[1:]:
        raise SystemExit("Supported option: --prepare-only")
    full = pd.read_csv(OUT / "full_period.csv")
    rolling = pd.read_csv(OUT / "rolling_windows.csv")
    rows = pd.concat([full, rolling], ignore_index=True)
    schedules = load_schedules(LOCAL)
    if len(full) != 66 or len(rolling) != 5214 or rows.duplicated(KEYS + ["candidate"]).any():
        raise AuditFailure("Incomplete or duplicate nine-policy replay set")
    if not np.isfinite(rows[list(METRICS)].to_numpy()).all():
        raise AuditFailure("Nonfinite performance metric")
    spy = rows.loc[rows.candidate == "SPY", KEYS + ["vol", "mdd", "cvar95"]]
    qqq = rows.loc[rows.candidate == "QQQ", KEYS + ["xirr"]]
    audited = rows.merge(spy, on=KEYS, suffixes=("", "_independent"), validate="many_to_one").merge(
        qqq.rename(columns={"xirr": "xirr_independent"}), on=KEYS, validate="many_to_one",
    )
    gates = (
        (audited.xirr > audited.xirr_independent),
        (audited.vol < audited.vol_independent),
        (audited.mdd > audited.mdd_independent),
        (audited.cvar95 > audited.cvar95_independent),
    )
    mismatches = sum(int((gate != audited[name]).sum()) for gate, name in zip(
        gates, ("beats_qqq", "vol_ok", "mdd_ok", "cvar_ok"), strict=True,
    ))
    mismatches += int((np.logical_and.reduce(gates) != audited["strict"]).sum())
    if mismatches:
        raise AuditFailure(f"Independent gate mismatches: {mismatches}")
    prior = pd.read_csv(ROOT / "research/conditional_policy/full_period.csv")
    uniform = pd.read_csv(ROOT / "research/conditional_policy/matched_control_full.csv")
    controls = full.loc[full.candidate.isin(["SPY", "QQQ", "M00", "M11"])].copy()
    controls["candidate"] = controls.candidate.replace({"M00": "B2_uniform", "M11": "B1_conditional"})
    reference = pd.concat([prior, uniform], ignore_index=True)
    comparison = controls.merge(reference, on=KEYS + ["candidate"], suffixes=("_new", "_old"),
                                validate="one_to_one")
    control_error = max(float((comparison[f"{m}_new"] - comparison[f"{m}_old"]).abs().max()) for m in METRICS)
    if len(comparison) != 24 or control_error > 1e-9:
        raise AuditFailure(f"Existing benchmark/B1/B2 reproduction failed: rows={len(comparison)}, error={control_error}")
    with (LOCAL / "replay_manifest.json").open() as handle:
        manifest = json.load(handle)
    if manifest["digest"] != fingerprint() or manifest["full_only"]:
        raise AuditFailure("Replay inputs changed or only full-period screening was run")
    paths: dict[tuple[str, str], ReplayOutput] = {}
    with (LOCAL / manifest["cache"]).open() as handle:
        for line in handle:
            item = json.loads(line)
            record = ReplayOutput(**item["result"])
            if record.daily_returns:
                paths[(str(record.metrics["cohort"]), str(record.metrics["candidate"]))] = record
    path_error = 0.0
    for record in paths.values():
        daily = np.asarray(record.daily_returns, dtype=float)
        wealth = np.r_[1.0, np.cumprod(1 + daily)]
        calculated = {
            "vol": float(daily.std(ddof=1) * np.sqrt(252)),
            "mdd": float((wealth / np.maximum.accumulate(wealth) - 1).min()),
            "cvar95": float(np.sort(daily)[:max(1, int(np.ceil(len(daily) * 0.05)))].mean()),
        }
        path_error = max(path_error, *(abs(value - float(record.metrics[name])) for name, value in calculated.items()))
    if len(paths) != 22 or path_error > 1e-12:
        raise AuditFailure(f"Daily path risk recomputation failed: paths={len(paths)}, error={path_error}")
    months = pd.period_range("2000-01", "2025-12", freq="M").astype(str).tolist()
    statistics: list[dict[str, str | float | int]] = []
    sensitivities: list[dict[str, str | float | int]] = []
    for family, treatment, control in PRIMARY_PAIRS:
        a = paths[("estimated_2000", treatment)].monthly_logs
        b = paths[("estimated_2000", control)].monthly_logs
        if set(a) != set(months) or set(b) != set(months):
            raise AuditFailure(f"{family}: missing paired calendar months")
        differences = np.array([a[month] - b[month] for month in months])
        statistics.append({"family": family, "treatment": treatment, "control": control,
                           **asdict(return_evidence(differences))})
        for label, first, last in (("dotcom", 2000, 2002), ("gfc", 2008, 2009), ("covid", 2020, 2020), ("inflation", 2022, 2022)):
            kept = np.array([not first <= int(month[:4]) <= last for month in months])
            sensitivities.append({"family": family, "excluded": label, "months": int(kept.sum()),
                                  "mean_log_difference": float(differences[kept].mean())})
    primary = pd.DataFrame(statistics)
    primary["p_holm"] = adjust_primary(primary.p_value.to_numpy(dtype=float))
    primary.to_csv(OUT / "primary_tests.csv", index=False)
    pd.DataFrame(sensitivities).to_csv(OUT / "leave_crisis_out.csv", index=False)
    economic = economic_comparisons(full)
    economic.to_csv(OUT / "economic_comparisons.csv", index=False)
    record = {
        "recorded_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "preregistered_design_commit": "cdf9f35", "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("numpy", "pandas", "scipy")},
        "full_rows": len(full), "rolling_rows": len(rolling), "daily_paths": len(paths),
        "gate_mismatches": mismatches, "control_max_error": control_error,
        "daily_risk_max_error": path_error, "replay_digest": manifest["digest"],
        "schedule_months": {name: len(schedule) for name, schedule in schedules.items()},
        "schedule_sha256": {f"h{i}": hashlib.sha256((LOCAL / f"h{i}_schedules.json").read_bytes()).hexdigest()
                            for i in (1, 2, 3)},
    }
    with (OUT / "run_manifest.json").open("w") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
    print(primary.to_string(index=False))
    print(economic.to_string(index=False))
    print(f"NEXT AUDIT COMPLETE {record}", flush=True)


if __name__ == "__main__":
    main()
