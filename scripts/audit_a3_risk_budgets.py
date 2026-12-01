"""Aggregate frozen A3 targets versus executed four-security USD risk exposure."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.engine.native_ledger import run_native_dca
from omq.research.conditional_inputs import execution_markets
from omq.research.risk_native_bundle import inputs, native_plan, policy_for
from omq.research.risk_program_inputs import ASSETS
from omq.research.risk_program_scenarios import empirical_es_loss
from omq.strategies.risk_program_distribution import FEASIBILITY_TOLERANCE
from scripts.run_regime_mapping import Job, Window

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/risk_lab"
OUT = ROOT / "research/risk_lab"
Array = NDArray[np.float64]


def budget_metrics(weights: Array, covariance: Array, scenarios: Array, caps: Array) -> dict[str, float | bool]:
    """Project NAV-scaled security weights without renormalizing invested capital.

    BIL is part of the frozen four-security forecast. Remaining USD cash,
    dividends receivable and sale proceeds have zero USD return here.
    Any KRW cash FX exposure is outside this projection and reported separately.
    """
    variance = float(weights @ covariance @ weights)
    sigma = float(np.sqrt(max(0.0, variance)))
    es = empirical_es_loss(scenarios @ weights)
    return {
        "risky_weight": float(weights[:3].sum()), "bil_weight": float(weights[3]),
        "cash_receivables_weight": 1 - float(weights.sum()),
        "sigma_to_cap": sigma / float(caps[0]), "es_to_cap": es / float(caps[1]),
        "sigma_exceedance": variance > float(caps[0]) ** 2 + FEASIBILITY_TOLERANCE,
        "es_exceedance": es > float(caps[1]) + FEASIBILITY_TOLERANCE,
    }


def main() -> None:
    published = pd.read_csv(OUT / "native_full_period.csv")
    published = published.loc[published.accounting.eq("taxed")].set_index(["cohort", "candidate"])
    bundle = inputs()
    with np.load(LOCAL / "allocation_inputs.npz", allow_pickle=False) as saved:
        funding = saved["funding_ns"]
        cutoff = saved["label_end_cutoff_ns"]
        months = saved["decision_month"].tolist()
        covariance = saved["cov_usd"]
        scenarios = saved["scenarios_usd_empirical"]
        caps = saved["spy_risk_caps"][:, :2]
    if not np.all(cutoff < funding):
        raise RuntimeError("A3 audit input uses immature labels")
    rows: list[dict[str, str | int | float | bool]] = []
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        market = execution_markets()[cohort]
        for name in ("A3_var", "A3_es"):
            plan = native_plan(Job(cohort, name, Window("full", first, "2025-12-01")))
            policy = policy_for(name, plan)
            result = run_native_dca(market, plan, policy_factory=lambda: policy)
            expected = published.loc[[(cohort, name)]].iloc[0]
            if not np.isclose(result.xirr, expected.xirr, rtol=0, atol=1e-12) or not np.isclose(
                result.terminal_krw, expected.terminal_krw, rtol=0, atol=0.01,
            ):
                raise RuntimeError(f"{cohort}/{name}: published account did not reproduce")
            holdings = result.daily_weights
            assert holdings is not None
            dates = pd.DatetimeIndex(holdings.index)
            decision_dates = pd.DatetimeIndex([record.snapshot.at_kst for record in result.decisions])
            close_ns = dates.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            decision_ns = decision_dates.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            positions = np.searchsorted(funding, close_ns, side="right") - 1
            decision_positions = np.searchsorted(funding, decision_ns, side="right") - 1
            fills = dates.searchsorted(decision_dates, side="right")
            if (positions < 0).any() or (decision_positions < 0).any() or (fills >= len(dates)).any():
                raise RuntimeError("A3 diagnostic dates lie outside the actual account")
            executed = holdings.loc[:, list(ASSETS)].to_numpy(dtype=float)
            target = np.array([
                [bundle.schedules[name][months[position]][asset] for asset in ASSETS]
                for position in decision_positions
            ])
            for stage, weights, records, krw in (
                ("target", target, decision_positions, np.zeros(len(target))),
                ("post_first_fill", executed[fills], decision_positions,
                 result.daily_cash.krw_weight.to_numpy(dtype=float)[fills]),
                ("daily_held_forecast", executed, positions,
                 result.daily_cash.krw_weight.to_numpy(dtype=float)),
            ):
                metrics = pd.DataFrame([
                    budget_metrics(weight, covariance[position], scenarios[position], caps[position])
                    for weight, position in zip(weights, records, strict=True)
                ])
                assigned = "sigma" if name == "A3_var" else "es"
                ratio = metrics[f"{assigned}_to_cap"].to_numpy(dtype=float)
                rows.append({
                    "cohort": cohort, "candidate": name, "stage": stage,
                    "reproduced": True, "checks": len(metrics),
                    "assigned_budget": "USD_sigma" if assigned == "sigma" else "USD_ES95_loss",
                    "mean_risky_weight": float(metrics.risky_weight.mean()),
                    "mean_bil_weight": float(metrics.bil_weight.mean()),
                    "mean_cash_receivables_weight": float(metrics.cash_receivables_weight.mean()),
                    "max_krw_cash_weight": float(np.max(krw)),
                    "assigned_exceedances": int(metrics[f"{assigned}_exceedance"].sum()),
                    "assigned_exceedance_rate": float(metrics[f"{assigned}_exceedance"].mean()),
                    "mean_assigned_risk_to_cap": float(ratio.mean()),
                    "median_assigned_risk_to_cap": float(np.median(ratio)),
                    "p95_assigned_risk_to_cap": float(np.quantile(ratio, 0.95)),
                    "max_assigned_risk_to_cap": float(ratio.max()),
                    "mean_sigma_to_cap": float(metrics.sigma_to_cap.mean()),
                    "mean_es_to_cap": float(metrics.es_to_cap.mean()),
                    "sigma_exceedances": int(metrics.sigma_exceedance.sum()),
                    "es_exceedances": int(metrics.es_exceedance.sum()),
                })
    pd.DataFrame(rows).to_csv(OUT / "a3_risk_budget_audit.csv", index=False)
    print(f"A3 BUDGET AUDIT COMPLETE accounts=4 aggregate_rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
