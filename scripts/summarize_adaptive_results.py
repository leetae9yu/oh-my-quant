"""Build aggregate evidence; partial full-sample QA never publishes final results."""

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from omq.research.adaptive_aggregate import account_names, investor_verdicts, load_accounts, primary_panel
from omq.research.adaptive_budget_diagnostics import risk_diagnostics
from omq.research.adaptive_diagnostics import account_diagnostics, rolling_stability
from omq.research.adaptive_evaluation import family_evidence
from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_forecast_evaluation import forecast_diagnostics
from omq.research.adaptive_market import load_adaptive_market
from omq.research.adaptive_registry import registered_policies
from omq.research.adaptive_replay import replay_fingerprint
from omq.research.adaptive_signal_io import cache_status, load_signals, preparation_fingerprint
from omq.research.adaptive_types import Mask
from omq.research.risk_program_inference import InferenceInputError

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--full-only", action="store_true", help="Local QA only; no final publication")
    args = parser.parse_args()
    preliminary = cast(bool, args.full_only)
    fingerprint = replay_fingerprint(ROOT)
    directory = ROOT / "data/processed/adaptive_models/accounts" / fingerprint
    records = load_accounts(directory, require_complete=not preliminary)
    if preliminary:
        records = records[records.full_sample].copy()
        if len(records) != 11 * len(account_names()):
            raise InferenceInputError(f"Full-sample QA needs1243 terminal jobs, found{len(records)}")
        output = ROOT / "data/processed/adaptive_models/analysis" / fingerprint / "full_qa"
    else:
        output = ROOT / "research/adaptive_models"
    output.mkdir(parents=True, exist_ok=True)
    verdicts = investor_verdicts(records)
    candidate_names = {spec.name for spec in registered_policies()}
    candidates = verdicts[verdicts.policy.isin(candidate_names)].copy()
    full = candidates[candidates.full_sample]
    records.to_csv(output / "adaptive_account_summary.csv", index=False)
    full.to_csv(output / "adaptive_full_sample_verdicts.csv", index=False)
    candidates[~candidates.full_sample].to_csv(output / "adaptive_rolling_verdicts.csv", index=False)
    rolling_stability(candidates).to_csv(output / "adaptive_rolling_stability.csv", index=False)
    panel = primary_panel(directory, records)
    evidence = pd.concat([family_evidence(panel, length) for length in (12, 6, 24)], ignore_index=True)
    evidence.to_csv(output / "adaptive_primary_inference.csv", index=False)
    bundle = load_adaptive_market()
    exposure, annual, crises = account_diagnostics(directory, records, bundle)
    exposure.to_csv(output / "adaptive_exposure_cost_diagnostics.csv", index=False)
    annual.to_csv(output / "adaptive_annual_returns.csv", index=False)
    crises.to_csv(output / "adaptive_crisis_rebound_diagnostics.csv", index=False)
    signal_directory = ROOT / "data/processed/adaptive_models/signals"
    source = preparation_fingerprint(ROOT)
    scores = forecast_diagnostics(bundle, feature_panel(bundle), signal_directory, source)
    scores.to_csv(output / "adaptive_forecast_diagnostics.csv", index=False)
    budgets, hedges = risk_diagnostics(bundle, directory, records, signal_directory, source)
    budgets.to_csv(output / "adaptive_risk_budget_diagnostics.csv", index=False)
    hedges.to_csv(output / "adaptive_hedge_covariance_diagnostics.csv", index=False)
    fit_rows: list[dict[str, str | int]] = []
    if cache_status(signal_directory, "P06", source) == "complete":
        years = np.asarray(bundle.native.closes.tz_convert("America/New_York").year, dtype=np.int64)
        for signal in load_signals(signal_directory, "P06", source):
            for year in map(int, np.unique(years)):
                selected = cast(Mask, years == year)
                failed = signal.forecasts["fit_failure"][selected] > 0
                ready = signal.ready[selected]
                fit_rows.append({
                    "model": signal.name, "origin_US_year": int(year),
                    "origins": int(selected.sum()), "ready_origins": int(ready.sum()),
                    "failed_fit_origins": int(failed.sum()),
                    "warmup_origins": int((~ready & ~failed).sum()),
                })
    pd.DataFrame(fit_rows).to_csv(output / "adaptive_fit_availability.csv", index=False)
    summary = {
        "generated_at_kst": str(pd.Timestamp.now(tz="Asia/Seoul")),
        "status": "preliminary_full_qa" if preliminary else "complete_registered_experiment",
        "replay_fingerprint": fingerprint, "preparation_fingerprint": source,
        "account_jobs": len(records), "completed_accounts": int(records.status.eq("complete").sum()),
        "failed_accounts": int(records.status.eq("failed").sum()),
        "mechanisms": 24, "candidate_policies": 48, "primary_comparisons": 72,
        "primary_holm_improvements": int(evidence[evidence.block_months.eq(12)].statistical_improvement.sum()),
        "strict_goal_full_taxed": [
            {"first": cohort, "evaluated": int(group.evaluated.sum()),
             "confirmed": int(group.strict_goal.sum()),
             "policies": group.loc[group.strict_goal, "policy"].tolist()}
            for cohort, group in full[full.accounting.eq("taxed")].groupby("first", sort=True)
        ],
        "diagnostics": {
            "crises": "ex-post five deepest SPY KRW TWR episodes per cohort; no trading use",
            "cost_variants": "path-dependent accounting sensitivities, not fixed-trade causal tax attribution",
            "turnover": "buys plus sells, including terminal liquidation, divided by average NAV and years",
            "forecasts": "paired mature label support; overlap-aware descriptive scores, no extra hypothesis tests",
            "P05": "after-withholding carry component is not scored as a gross total-return forecast",
            "P06": "zero-mean moment model; summed 21-day variance versus squared compounded return is an approximation",
            "P11": "historical unconditional/tail covariance at ready account decisions, not future hedge guarantees",
            "P14": "security-sleeve marginal heuristic; separate uncovered USD cash FX exposure; no joint coverage guarantee",
            "P17": "target and post-fill cushion exposures; the .80 wealth floor is aspirational",
            "P20": "same-known-origin historical paths; realized USD cash includes causal FX; no full-account MDD guarantee",
        },
    }
    _ = (output / "adaptive_results_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"ADAPTIVE SUMMARY COMPLETE status={summary['status']} jobs={len(records)} directory={output}", flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
