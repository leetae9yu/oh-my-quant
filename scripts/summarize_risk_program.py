"""Publish aggregate-only primary evidence after every required execution."""

import json

import numpy as np
import pandas as pd

from omq.research.risk_native_bundle import LOCAL, ROOT
from omq.research.risk_program_assembly import (
    benchmark_contrasts, equity_contrasts, family_panel,
    load_primary_accounts, portfolio_contrasts,
)
from omq.research.risk_program_inference import adjust_registered_family, synchronous_evidence
from scripts.run_retail_risk_program import fingerprint as retail_fingerprint
from scripts.run_risk_native_program import fingerprint as native_fingerprint

OUT = ROOT / "research/risk_lab"


def main() -> None:
    for name, current in (
        ("native_replay_manifest.json", native_fingerprint()),
        ("retail_replay_manifest.json", retail_fingerprint()),
    ):
        saved = json.loads((LOCAL / name).read_text())
        if saved["digest"] != current:
            raise RuntimeError(f"{name}: source/input fingerprint changed after execution")
    native = load_primary_accounts(LOCAL / "native_replay_manifest.json", "estimated_2000")
    retail = load_primary_accounts(LOCAL / "retail_replay_manifest.json", "retail_2008")
    contrasts = portfolio_contrasts(native, retail)
    contrasts += equity_contrasts(
        pd.read_csv(OUT / "equity_risk_monthly_metrics.csv"),
        pd.read_csv(OUT / "equity_risk_annual_fit_audit.csv"),
    )
    contrasts += benchmark_contrasts(pd.read_parquet(LOCAL / "monthly_paired_losses.parquet"))
    panel = family_panel(contrasts)
    evidence = pd.concat([
        adjust_registered_family(synchronous_evidence(panel, block_months=block))
        for block in (6, 12, 24)
    ], ignore_index=True)
    evidence["primary_block_length"] = evidence.block_months.eq(12)
    evidence["statistic"] = np.where(
        evidence.comparison.str.startswith("R|"), "N252 minus treatment monthly mean FZ loss",
        np.where(evidence.comparison.str.startswith("E"), "base minus treatment monthly mean QLIKE",
                 "treatment minus control monthly log TWR"),
    )
    evidence.to_csv(OUT / "primary_inference.csv", index=False)
    pd.DataFrame(
        panel.improvements, index=panel.months, columns=panel.identifiers,
    ).to_csv(LOCAL / "primary_monthly_improvements.csv", index_label="month")
    for source, destination in (
        ("score_aggregates.parquet", "risk_score_summary.csv"),
        ("calibration_aggregates.parquet", "risk_calibration_summary.csv"),
    ):
        pd.read_parquet(LOCAL / source).to_csv(OUT / destination, index=False)
    eras: list[dict[str, str | float | int]] = []
    for first, last in (("2000-01", "2006-12"), ("2007-01", "2014-12"), ("2015-01", "2025-12")):
        mask = np.array([first <= month <= last for month in panel.months])
        for column, name in enumerate(panel.identifiers):
            values = panel.improvements[mask, column]
            finite = values[np.isfinite(values)]
            eras.append({
                "comparison": name, "first": first, "last": last, "months": len(finite),
                "mean_improvement": float(finite.mean()) if len(finite) else float("nan"),
                "positive_month_share": float((finite > 0).mean()) if len(finite) else float("nan"),
            })
    pd.DataFrame(eras).to_csv(OUT / "era_stability.csv", index=False)
    primary = evidence.loc[evidence.primary_block_length]
    print(
        f"RISK PROGRAM SUMMARY comparisons={len(primary)} "
        f"available={primary.status.eq('observed').sum()} "
        f"holm_improvements={primary.statistical_improvement.sum()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
