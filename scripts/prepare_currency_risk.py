"""Prepare preregistered H2 K0/K1 schedules and diagnostics.

Usage: uv run python -m scripts.prepare_currency_risk
Writes ignored artifacts under data/processed/next_experiments/.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
from numpy.typing import NDArray

from omq.research.conditional_inputs import holding_panel, learning_daily
from omq.research.currency_risk import (
    CommonCurrencyHistory,
    CurrencyRiskInputError,
    common_matured_history,
    currency_panels,
    estimate_currency_risk,
    forecast_risk,
)
from omq.strategies.conditional_allocator import (
    ASSETS,
    AllocationError,
    AllocationProblem,
    AllocationResult,
    bil_target,
    optimize,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/next_experiments"
SPEC = ROOT / "research/next_experiments/next_hypotheses_2026-10-03.md"
FX = ROOT / "data/raw/fx_gbp_daily_h2.parquet"
FIRST_MONTH = pd.Period("2000-01", freq="M")
LAST_MONTH = pd.Period("2025-12", freq="M")
QLD_FIRST_MONTH = pd.Period("2006-07", freq="M")
SPEC_COMMIT = "cdf9f35c60f8a770c6f04268369e681b20c67b81"
INPUTS = (
    "data/raw/crsp_etf_daily.parquet",
    "data/raw/crsp_qld_daily.parquet",
    "data/raw/fx_gbp_daily.parquet",
    "data/raw/fx_gbp_daily_h2.parquet",
    "data/raw/lbma_gold_pm.parquet",
    "data/raw/long_history.parquet",
    "data/raw/treasury_yields.parquet",
)
CODE = (
    "src/omq/research/conditional_inputs.py",
    "src/omq/research/conditional_moments.py",
    "src/omq/research/currency_risk.py",
    "src/omq/strategies/conditional_allocator.py",
    "scripts/prepare_currency_risk.py",
    "scripts/run_routing_multi.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _history_evidence(history: CommonCurrencyHistory) -> dict[str, str | float | int]:
    return {
        "common_observations": len(history.label_months),
        "first_label_month": history.label_months[0],
        "last_label_month": history.label_months[-1],
        "first_fx_source_date": history.first_fx_source_date,
        "last_fx_source_date": history.last_fx_source_date,
        "max_fx_staleness_days": history.max_fx_staleness_days,
        "common_label_index_sha256": hashlib.sha256(
            "|".join(history.label_months).encode()
        ).hexdigest(),
    }


def _diagnostic(
    month: pd.Period,
    model: str,
    result: AllocationResult,
    history: CommonCurrencyHistory,
    covariance_usd: np.ndarray,
    covariance_krw: np.ndarray,
    risk_cap_currency: str,
    expected_usd: np.ndarray,
) -> dict[str, str | float | int | bool]:
    weights = result.weights
    evidence = _history_evidence(history)
    bil = np.zeros(len(ASSETS))
    bil[ASSETS.index("BIL")] = 1.0
    row: dict[str, str | float | int | bool] = {
        "month": str(month),
        "model": model,
        "status": "complete",
        "mean_currency": "USD",
        "risk_currency": risk_cap_currency,
        "risk_forecast": result.forecast_risk,
        "risk_cap": result.risk_cap,
        "forecast_risk_usd": forecast_risk(weights, covariance_usd),
        "forecast_risk_krw": forecast_risk(weights, covariance_krw),
        "bil100_risk_usd": forecast_risk(bil, covariance_usd),
        "bil100_risk_krw": forecast_risk(bil, covariance_krw),
        "objective": result.objective,
        "target_change": result.target_change,
        "iterations": result.iterations,
        "convergence_message": result.convergence_message,
        "last_label_end": history.label_end.max().isoformat(),
        "funding": history.funding.isoformat(),
        "maturity_margin_seconds": (
            history.funding - history.label_end.max()
        ).total_seconds(),
        "mean_usd_sha256": hashlib.sha256(expected_usd.tobytes()).hexdigest(),
        **evidence,
    }
    return row


def prepare() -> None:
    """Generate H2 schedules without running portfolio replays."""
    raw_fx = pd.read_parquet(FX)
    panels = currency_panels(holding_panel(learning_daily()), raw_fx)
    columns = panels.usd.returns.columns
    positions = columns.get_indexer(pd.Index(ASSETS))
    if (positions < 0).any():
        raise CurrencyRiskInputError("H2 assets are absent from the holding panel")
    schedules: dict[str, dict[str, dict[str, float]]] = {"K0": {}, "K1": {}}
    previous = {"K0": bil_target(), "K1": bil_target()}
    diagnostics: list[dict[str, str | float | int | bool]] = []
    failure: AllocationError | None = None
    alignment_evidence: dict[str, str | float | int] | None = None

    for funding in panels.usd.funding:
        month = pd.Period(funding.tz_localize(None), freq="M")
        if month < FIRST_MONTH or month > LAST_MONTH:
            continue
        history = common_matured_history(panels, funding)
        alignment_evidence = _history_evidence(history)
        estimate = estimate_currency_risk(history)
        expected = estimate.mean_usd[positions]
        covariance = {
            "K0": estimate.covariance_usd[np.ix_(positions, positions)],
            "K1": estimate.covariance_krw[np.ix_(positions, positions)],
        }
        caps = {"K0": estimate.risk_cap_usd, "K1": estimate.risk_cap_krw}
        for model in ("K0", "K1"):
            try:
                result = optimize(AllocationProblem(
                    expected,
                    covariance[model],
                    caps[model],
                    previous[model],
                    month >= QLD_FIRST_MONTH,
                ))
            except AllocationError as error:
                diagnostics.append({
                    "month": str(month),
                    "model": model,
                    "status": "infeasible",
                    "mean_currency": "USD",
                    "risk_currency": "USD" if model == "K0" else "KRW",
                    "failure": str(error),
                    **_history_evidence(history),
                })
                failure = error
                break
            schedules[model][str(month)] = result.as_weights()
            diagnostics.append(_diagnostic(
                month,
                model,
                result,
                history,
                covariance["K0"],
                covariance["K1"],
                "USD" if model == "K0" else "KRW",
                expected,
            ))
            previous[model] = result.weights
        if failure is not None:
            break

    actual = raw_fx.loc[raw_fx["exrattpd"] == "AR"].pivot(
        index="date", columns="tocurd", values="exratd"
    )[["KRW", "USD"]].dropna()
    actual_days: NDArray[np.datetime64] = actual.index.to_numpy(
        dtype="datetime64[D]"
    )
    status = "infeasible" if failure is not None else "complete"
    provenance = {
        "generated_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "status": status,
        "failure": None if failure is None else str(failure),
        "binding_spec_commit": SPEC_COMMIT,
        "spec_sha256": _sha256(SPEC),
        "input_sha256": {name: _sha256(ROOT / name) for name in INPUTS},
        "code_sha256": {name: _sha256(ROOT / name) for name in CODE},
        "fx_quotation": "Compustat AR units per GBP; USDKRW=KRW/GBP divided by USD/GBP",
        "fx_point_in_time": "latest H2-only quote dated strictly before each US execution date",
        "baseline_execution_fx_unchanged": "data/raw/fx_gbp_daily.parquet",
        "fx_raw_first_date": str(np.min(actual_days)),
        "fx_raw_last_date": str(np.max(actual_days)),
        "fx_common_quote_days": len(actual),
        "fx_alignment_evidence": alignment_evidence,
        "holding_return_contract": "execution_close_to_next_execution_close",
        "krw_conversion": "1+r_KRW=(1+r_USD)*(FX_end/FX_start)",
        "maturity_rule": "label_end_strictly_before_funding",
        "training_observations": 120,
        "common_mask_for_k0_k1": True,
        "uniform_probability_states": 4,
        "shared_mean_currency": "USD",
        "risk_cap": "0.9 times same-currency SPY sample standard deviation",
        "qld_first_eligible_month": str(QLD_FIRST_MONTH),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _ = (OUT / "h2_schedules.json").write_text(
        json.dumps(schedules, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    pd.DataFrame(diagnostics).to_parquet(
        OUT / "h2_diagnostics.parquet", index=False
    )
    _ = (OUT / "h2_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    if failure is not None:
        raise failure
    expected_months = len(pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"))
    if any(len(schedule) != expected_months for schedule in schedules.values()):
        raise CurrencyRiskInputError(
            "H2 schedules do not cover every 2000-2025 funding"
        )
    print(f"wrote H2 currency-risk artifacts: {OUT}")


def main() -> None:
    if "--help" in sys.argv[1:]:
        print(__doc__)
        return
    if sys.argv[1:]:
        raise SystemExit(f"unknown arguments: {sorted(sys.argv[1:])}")
    prepare()


if __name__ == "__main__":
    main()
