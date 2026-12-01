"""Descriptive target-sleeve risk realizations, never a new policy selection gate."""

import json
import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.models.factors import filter_probabilities
from omq.research.conditional_inputs import holding_panel, learning_daily
from omq.research.conditional_moments import Moments, matured_window
from omq.research.currency_risk import (
    common_matured_history, compustat_usdkrw, currency_panels,
    preceding_fx, uniform_moments,
)
from omq.research.moment_ablation import CANDIDATES, crossed_moments, decision_probabilities
from omq.research.next_replay import LOCAL, ROOT, load_schedules
from omq.strategies.conditional_allocator import ASSETS
from omq.strategies.four_regime import weekly_factors
from scripts.prepare_moment_ablation import _load_model
from scripts.run_next_experiments import OUT
from scripts.run_routing_multi import daily_inputs

def holding_realization(
    daily: pd.DataFrame, endpoints: tuple[pd.Timestamp, pd.Timestamp], weights: np.ndarray,
) -> tuple[float, float]:
    """Buy-and-hold target return and sum of daily squared returns over (start,end]."""
    start, end = endpoints
    sample = daily.loc[(daily.index > start) & (daily.index <= end), list(ASSETS)].to_numpy(dtype=float)
    if not len(sample) or not np.isfinite(sample).all():
        raise RuntimeError("Realization requires a complete finite holding-period path")
    wealth = np.r_[1.0, np.cumprod(1 + sample, axis=0) @ weights]
    returns = wealth[1:] / wealth[:-1] - 1
    return float(wealth[-1] - 1), float(returns @ returns)


def main() -> None:
    daily = learning_daily()
    panel = holding_panel(daily)
    schedules = load_schedules(LOCAL)
    weekly, week_ends = weekly_factors(daily_inputs())
    probabilities = decision_probabilities(
        panel.funding, kst_closes(week_ends), filter_probabilities(weekly, _load_model()),
    )
    raw_fx = pd.read_parquet(ROOT / "data/raw/fx_gbp_daily_h2.parquet")
    panels = currency_panels(panel, raw_fx)
    fx = preceding_fx(compustat_usdkrw(raw_fx), pd.DatetimeIndex(daily.returns.index)).levels
    krw_daily = (1 + daily.returns).mul(fx / fx.shift(1), axis=0) - 1
    positions = panel.returns.columns.get_indexer(pd.Index(ASSETS))
    risks: list[dict[str, str | float | bool]] = []
    covariances: list[dict[str, str | float]] = []
    for row, funding in enumerate(panel.funding):
        month = str(panel.returns.index[row])
        if not "2000-01" <= month <= "2025-12":
            continue
        history = matured_window(panel, probabilities, funding)
        crossed = crossed_moments(history, probabilities.loc[month].to_numpy(dtype=float))
        common = common_matured_history(panels, funding)
        usd, krw = uniform_moments(common.usd), uniform_moments(common.krw)
        estimates: list[tuple[str, str, Moments]] = [
            (name, "USD", crossed.select(name)) for name in CANDIDATES
        ]
        estimates.extend((name, currency, moments) for name in ("K0", "K1")
                         for currency, moments in (("USD", usd), ("KRW", krw)))
        start, end = panel.execution[row], panel.label_end[row]
        observed = not pd.isna(end)
        for name, currency, moments in estimates:
            weights = np.array([schedules[name][month].get(asset, 0) for asset in ASSETS])
            mean = float(weights @ moments.mean[positions])
            covariance = moments.covariance[np.ix_(positions, positions)]
            predicted = float(weights @ covariance @ weights)
            record: dict[str, str | float | bool] = {
                "month": month, "candidate": name, "currency": currency,
                "execution_at_kst": start.isoformat(),
                "label_end_kst": end.isoformat() if observed else "",
                "observed": observed, "forecast_mean_for_risk": mean,
                "forecast_variance": predicted, "forecast_risk": float(np.sqrt(predicted)),
            }
            if observed:
                realized, rv = holding_realization(
                    daily.returns if currency == "USD" else krw_daily, (start, end), weights,
                )
                expected_label = float(weights @ (
                    panel.returns if currency == "USD" else panels.krw.returns
                ).iloc[row].to_numpy(dtype=float)[positions])
                if abs(realized - expected_label) > 1e-10:
                    raise RuntimeError("Daily target path does not reproduce the holding label")
                record.update({
                    "holding_return": realized, "realized_variance_proxy": rv,
                    "realized_risk_proxy": float(np.sqrt(rv)),
                    "risk_error": float(np.sqrt(rv) - np.sqrt(predicted)),
                    "absolute_variance_error": abs(rv - predicted),
                    "squared_holding_residual": (realized - mean) ** 2,
                })
            risks.append(record)
            if name in CANDIDATES:
                for a, asset_a in enumerate(ASSETS):
                    for b, asset_b in enumerate(ASSETS):
                        covariances.append({
                            "month": month, "candidate": name, "asset_a": asset_a,
                            "asset_b": asset_b, "covariance": float(covariance[a, b]),
                        })
    table = pd.DataFrame(risks)
    table.to_parquet(LOCAL / "holding_risk_diagnostics.parquet", index=False)
    pd.DataFrame(covariances).to_parquet(LOCAL / "h1_covariances.parquet", index=False)
    table.loc[table.observed].groupby(["candidate", "currency"]).agg(
        periods=("month", "size"), mean_forecast_risk=("forecast_risk", "mean"),
        mean_realized_risk_proxy=("realized_risk_proxy", "mean"),
        mean_risk_error=("risk_error", "mean"),
        mean_absolute_variance_error=("absolute_variance_error", "mean"),
        mean_squared_holding_residual=("squared_holding_residual", "mean"),
    ).reset_index().to_csv(OUT / "risk_forecast_summary.csv", index=False)
    with (OUT / "diagnostic_risk_manifest.json").open("w") as handle:
        json.dump({
            "records": len(table), "unobserved_terminal_records": int((~table.observed).sum()),
            "covariance_entries": len(covariances),
            "realization": "fixed target buy-and-hold gross sleeve; sum of daily squared returns over (execution,label_end]",
            "krw_mean": "uniform KRW moment for risk residual only; optimizer still uses USD mean",
            "policy_changed": False,
        }, handle, indent=2)
    print("NEXT RISK DIAGNOSTICS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
