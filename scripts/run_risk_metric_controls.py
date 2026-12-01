"""Run the frozen 400-path risk-metric benchmark with known conditional truth."""

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from omq.research.risk_calibration import coverage_diagnostics, es_calibration_moment
from omq.research.risk_dgp import Case, simulate_risk_path
from omq.research.risk_scores import fz_score, normal_tail, t5_tail

ROOT: Final = Path(__file__).resolve().parents[1]
LOCAL: Final = ROOT / "data/processed/risk_lab"
OUT: Final = ROOT / "research/risk_lab"
CASES: Final[tuple[Case, ...]] = ("gaussian", "student5", "garch", "variance_break")


def main() -> None:
    rows: list[dict[str, str | float | int | bool]] = []
    for case_number, case in enumerate(CASES):
        for replication in range(100):
            path = simulate_risk_path(case, 20261004 + case_number * 10_000 + replication)
            y = path.returns[path.warmup:]
            truth = path.conditional_variance[path.warmup:]
            lagged = path.conditional_variance[path.warmup - 21:-21]
            variants = {
                "oracle": truth,
                "fixed_normal": np.full(len(y), 0.0001),
                "stale_21": lagged,
                "under_scale": truth * 0.25,
                "over_scale": truth * 4,
                "wrong_es_only": truth,
            }
            for alpha in (0.05, 0.01):
                oracle_tail = t5_tail(0, 1, alpha) if case == "student5" else normal_tail(0, 1, alpha)
                normal = normal_tail(0, 1, alpha)
                for name, variance in variants.items():
                    unit = normal if name == "fixed_normal" else oracle_tail
                    q, e = unit.q * np.sqrt(variance), unit.e * np.sqrt(variance)
                    if name == "wrong_es_only":
                        e = e * 1.5
                    scores = np.fromiter(
                        (fz_score(float(a), float(b), float(c), alpha) for a, b, c in zip(y, q, e, strict=True)),
                        dtype=float, count=len(y),
                    )
                    coverage = coverage_diagnostics(y, q, alpha)
                    rows.append({
                        "case": case, "replication": replication, "model": name,
                        "alpha": alpha, "observations": len(y),
                        "mean_fz": float(scores.mean()),
                        "mean_pinball": float(((y <= q) - alpha) @ (q - y) / len(y)),
                        "mean_qlike": float(np.mean(np.log(variance) + y**2 / variance)),
                        "exception_rate": coverage.exception_rate_inclusive,
                        "uc_exact_reject": coverage.binomial_exact_p_value < 0.05,
                        "cc_asymptotic_available": coverage.bernoulli_test_valid,
                        "cc_asymptotic_reject": (
                            float(coverage.conditional_coverage_p_value < 0.05)
                            if coverage.bernoulli_test_valid else float("nan")
                        ),
                        "es_moment": es_calibration_moment(y, q, e, alpha),
                    })
        print(f"METRIC CONTROL case={case} paths=100 COMPLETE", flush=True)
    table = pd.DataFrame(rows)
    LOCAL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_parquet(LOCAL / "metric_control_replications.parquet", index=False)
    summary = table.groupby(["case", "model", "alpha"]).agg(
        replications=("replication", "size"), mean_fz=("mean_fz", "mean"),
        std_fz=("mean_fz", "std"), mean_pinball=("mean_pinball", "mean"),
        mean_qlike=("mean_qlike", "mean"), exception_rate=("exception_rate", "mean"),
        uc_exact_rejection_rate=("uc_exact_reject", "mean"),
        cc_available_replications=("cc_asymptotic_available", "sum"),
        cc_asymptotic_rejection_rate=("cc_asymptotic_reject", "mean"),
        es_moment=("es_moment", "mean"),
    ).reset_index()
    summary["fz_monte_carlo_se"] = summary.std_fz / np.sqrt(summary.replications)
    summary.to_csv(OUT / "metric_control_summary.csv", index=False)
    print("METRIC CONTROLS COMPLETE paths=400 records=4800", flush=True)


if __name__ == "__main__":
    main()
