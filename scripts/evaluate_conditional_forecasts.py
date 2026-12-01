"""Apply the frozen joint A/C inference and stop rules after both forecasts exist."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from omq.research.conditional_evaluation import paired_evidence, stage_decisions

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/conditional_policy"
OUT = ROOT / "research/conditional_policy"
FAMILIES = {
    "A": ("a_forecasts.parquet", "event", "A0_additive", "A1_interactions", "frequency"),
    "C": ("c_forecasts.parquet", "target", "C0_unrestricted", "C1_constrained", "historical_mean"),
}
CRISES = {"dotcom": (2000, 2001, 2002), "gfc": (2008, 2009), "covid": (2020,), "inflation": (2022,)}


def main() -> None:
    """Publish only aggregate losses; monthly predictions and labels remain local."""
    primary_rows: list[dict[str, str | int | float | bool]] = []
    block_rows: list[dict[str, str | int | float | bool]] = []
    sensitivity_rows: list[dict[str, str | int | float | bool]] = []
    for family, (filename, target, control, treatment, baseline) in FAMILIES.items():
        frame = pd.read_parquet(LOCAL / filename)
        frame.index = pd.PeriodIndex(frame.pop("month"), freq="M")
        first = pd.Period("2000-01", freq="M")
        last = pd.Period("2025-09" if family == "A" else "2025-12", freq="M")
        frame = frame.loc[(frame.index >= first) & (frame.index <= last)]
        required = [target, control, treatment, baseline] + (["trend"] if family == "A" else [])
        common = frame.dropna(subset=required)
        common = common.loc[:, required]
        losses = pd.DataFrame({
            model: np.square(common[model] - common[target])
            for model in required if model != target
        })
        difference = losses[treatment] - losses[control]
        calendar = pd.period_range(first, difference.index[-1], freq="M")
        evidence = paired_evidence(difference.reindex(calendar).to_numpy(dtype=float))
        block_consistency = True
        useful = True
        for name, start, end in (("A", "2000-01", "2012-12"), ("B", "2013-01", str(last))):
            chosen = losses.loc[(losses.index >= pd.Period(start, "M"))
                                & (losses.index <= pd.Period(end, "M"))]
            paired = chosen[treatment] - chosen[control]
            detail = paired_evidence(paired.to_numpy(dtype=float))
            improvement = detail.difference < 0
            usefulness = float(chosen[treatment].mean()) < float(chosen[baseline].mean())
            block_consistency = block_consistency and improvement
            useful = useful and usefulness
            row = {
                "family": family, "block": name, "first": str(chosen.index[0]),
                "last": str(chosen.index[-1]), "n": len(chosen),
                "control_loss": float(chosen[control].mean()),
                "treatment_loss": float(chosen[treatment].mean()),
                "baseline_loss": float(chosen[baseline].mean()),
                "treatment_r2_or_skill": 1 - float(chosen[treatment].sum() / chosen[baseline].sum()),
                "difference": detail.difference, "ci_low": detail.low, "ci_high": detail.high,
            }
            if family == "A":
                row["trend_loss"] = float(chosen["trend"].mean())
            block_rows.append(row)
        primary_rows.append({
            "family": family, **asdict(evidence), "block_consistency": block_consistency,
            "useful_vs_baseline": useful,
        })
        for episode, years in CRISES.items():
            kept = difference.loc[~pd.PeriodIndex(difference.index, freq="M").year.isin(years)]
            sensitivity_rows.append({
                "family": family, "removed_origin_years": episode, "n": len(kept),
                "mean_loss_difference": float(kept.mean()),
            })
    primary = stage_decisions(pd.DataFrame(primary_rows))
    OUT.mkdir(parents=True, exist_ok=True)
    primary.to_csv(OUT / "primary_tests.csv", index=False)
    pd.DataFrame(block_rows).to_csv(OUT / "predictive_screen.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(OUT / "leave_crisis_out.csv", index=False)
    decision = dict(zip(primary["family"].astype(str), primary["pass"].astype(bool), strict=True))
    _ = (LOCAL / "stage_decisions.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(primary.to_string(index=False))
    print("FORECAST GATES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
