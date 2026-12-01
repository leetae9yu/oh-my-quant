"""Reproduce full-cohort cash policies and audit their realized account states."""

from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.native_ledger import run_native_dca
from omq.research.conditional_inputs import execution_markets
from omq.research.risk_native_bundle import CASH_NAMES, inputs, native_plan, policy_for
from omq.research.risk_program_inputs import ASSETS
from omq.strategies.cash_risk_policies import StateAwarePolicy
from scripts.run_regime_mapping import Job, Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/risk_lab"


def main() -> None:
    published = pd.read_csv(OUT / "native_full_period.csv")
    published = published.loc[published.accounting.eq("taxed")].set_index(["cohort", "candidate"])
    bundle = inputs()
    rows: list[dict[str, str | float | int | bool]] = []
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        market = execution_markets()[cohort]
        for name in ("SPY", "QQQ", *CASH_NAMES):
            job = Job(cohort, name, Window("full", first, "2025-12-01"))
            plan = native_plan(job)
            policy = policy_for(name, plan)
            result = run_native_dca(market, plan, policy_factory=lambda: policy)
            expected = published.loc[[(cohort, name)]].iloc[0]
            qqq_xirr = published.loc[[(cohort, "QQQ")]]["xirr"].to_numpy(dtype=float).item()
            if not np.isclose(result.xirr, expected.xirr, rtol=0, atol=1e-12):
                raise RuntimeError(f"{cohort} {name}: XIRR reproduction failed")
            if not np.isclose(result.terminal_krw, expected.terminal_krw, rtol=0, atol=0.01):
                raise RuntimeError(f"{cohort} {name}: terminal cash reproduction failed")
            cash = result.daily_cash
            row: dict[str, str | float | int | bool] = {
                "cohort": cohort, "candidate": name, "reproduced": True,
                "mean_krw_cash_weight": float(cash.krw_weight.mean()),
                "mean_spendable_usd_weight": float(cash.usd_weight.mean()),
                "mean_pending_sales_weight": float(cash.pending_sales_weight.mean()),
                "max_pending_sales_weight": float(cash.pending_sales_weight.max()),
                "pending_sale_days": int(cash.pending_sales_weight.gt(0).sum()),
                "xirr_gap_vs_immediate_qqq_pp": 100 * (result.xirr - qqq_xirr),
            }
            if isinstance(policy, StateAwarePolicy):
                holdings = result.daily_weights
                assert holdings is not None
                ratios: list[float] = []
                excess = 0
                for decision in result.decisions:
                    at = decision.snapshot.at_kst
                    month = str(at.tz_localize(None).to_period("M"))
                    forecast = bundle.forecasts[month]
                    close = market.closes[int(market.closes.searchsorted(at, side="right"))]
                    securities = holdings.loc[close, list(ASSETS)].to_numpy(dtype=float)
                    krw = cash.loc[[close], "krw_weight"].to_numpy(dtype=float).item()
                    exposure = np.r_[securities, krw, 1 - float(securities.sum()) - krw]
                    variance = float(exposure @ forecast.covariance @ exposure)
                    ratios.append(float(np.sqrt(max(variance, 0))) / forecast.volatility_cap)
                    excess += int(variance > forecast.volatility_cap**2 + 1e-7)
                row.update({
                    "post_fill_checks": len(ratios),
                    "post_fill_exposure_above_forecast_cap": excess,
                    "max_post_fill_forecast_sigma_to_cap": max(ratios),
                })
                for action, label in enumerate(("desired", "current", "midpoint", "krw_cash")):
                    row[f"action_{label}_count"] = sum(record["action"] == action for record in policy.diagnostics)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "stateful_account_audit.csv", index=False)
    print(f"STATEFUL ACCOUNT AUDIT COMPLETE replays={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
