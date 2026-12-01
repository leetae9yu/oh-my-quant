"""Recompute audited supplementary diagnostics without changing trained predictions.

Annual fit stamps remain untouched. Every recorded input, specification and
non-diagnostic source hash must still match the executed fit. The two explicitly
derived-only modules cannot affect fitting; their old/new hashes are retained.
"""

import json
from datetime import datetime
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

from omq.research.equity_risk_artifacts import ArtifactPaths, file_sha256
from omq.research.equity_risk_runner import RunConfig, aggregate_artifacts

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/risk_lab/equity_risk_models"
OUT = ROOT / "research/risk_lab"
DERIVED_ONLY = {"equity_risk_diagnostics.py", "equity_risk_portfolios.py"}


@cache
def digest(path: str) -> str:
    return file_sha256(Path(path))


def main() -> None:
    paths = ArtifactPaths(LOCAL, OUT)
    prediction_hashes: dict[str, str] = {}
    changes: dict[str, dict[str, str]] = {}
    for year in range(2000, 2026):
        state = json.loads(paths.state(year).read_text())
        if state["status"] != "complete":
            raise RuntimeError(f"{year}: incomplete fit")
        fingerprint = state["fingerprint"]
        for path, expected in fingerprint["input_files"].items():
            if digest(path) != expected:
                raise RuntimeError(f"Fit input changed: {path}")
        specification = ROOT / "research/risk_lab/preregistered_risk_model_program.md"
        if digest(str(specification)) != fingerprint["specification"]:
            raise RuntimeError("Frozen specification changed")
        for path, expected in fingerprint["code_files"].items():
            actual = digest(path)
            if Path(path).name in DERIVED_ONLY:
                changes[path] = {"executed_fit_version": expected, "diagnostic_version": actual}
            elif actual != expected:
                raise RuntimeError(f"Prediction-capable source changed: {path}")
        prediction_hashes[str(year)] = file_sha256(paths.prediction(year))
    primary_files = ("equity_risk_monthly_metrics.csv", "equity_risk_model_summary.csv")
    primary_before = {name: file_sha256(OUT / name) for name in primary_files}
    aggregate_artifacts(RunConfig(ROOT, ROOT / "data/processed/risk_lab/equity_panel", paths, 2000, 2025))
    for year, expected in prediction_hashes.items():
        if file_sha256(paths.prediction(int(year))) != expected:
            raise RuntimeError(f"Diagnostic recomputation changed predictions for {year}")
    for name, expected in primary_before.items():
        if file_sha256(OUT / name) != expected:
            raise RuntimeError(f"Diagnostic recomputation changed primary scores: {name}")
    payload = {
        "verified_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "all_prediction_capable_sources_verified": True,
        "all_prediction_files_unchanged": True,
        "primary_scores_unchanged": True,
        "prediction_sha256": prediction_hashes,
        "derived_source_changes": {
            str(Path(path).relative_to(ROOT)): versions for path, versions in changes.items()
        },
        "recompute_script_sha256": file_sha256(Path(__file__)),
        "portfolio_interpretation": (
            "Unit-notional low/high leg spread with within-leg drift and one-way "
            "traded-notional transaction-cost proxy; no funded short account, borrow, financing or tax."
        ),
    }
    (OUT / "equity_diagnostic_audit.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print("EQUITY DIAGNOSTICS COMPLETE years=26 predictions_unchanged=true primary_scores_unchanged=true", flush=True)


if __name__ == "__main__":
    main()
