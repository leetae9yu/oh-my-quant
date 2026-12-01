"""Retrospective VIX incremental-value test, not a point-in-time 2000 replay.

Usage: uv run python -m scripts.check_vix_quarter_tail
The 2026 January-August development period is not a holdout.
Before the 2003 VIX methodology change the contemporaneous index was VXO;
the historical VIX series cannot establish an executable 2000 allocation.
"""

import csv
import hashlib
import io
import sys
from urllib.request import urlopen

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioPlan, PortfolioResult, run_portfolio_dca
from omq.strategies.qqq_quarter_tail import DEFAULT, quarterly_qqq_tail_weights
from omq.strategies.vix_quarter_tail import quarterly_vix_tail_weights
from scripts.run_portfolio_backtests import MARKETS, PORTFOLIOS
from scripts.run_ridge_baseline import features
from scripts.run_taxed_dotcom_benchmarks import market as estimated_market

URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
BLOCKS = (("2021-23", "2021-01", "2023-12"), ("2024-25", "2024-01", "2025-12"))


def main() -> None:
    """Print exact-date Brier scores, then costed results only on predictive success."""
    with urlopen(URL, timeout=30) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    table = pd.read_csv(io.BytesIO(content))
    table.columns = table.columns.str.strip()
    vix = pd.Series(
        pd.to_numeric(table["CLOSE"], errors="raise").to_numpy(dtype=float),
        index=pd.to_datetime(table["DATE"], format="%m/%d/%Y"),
        name="VIX_CLOSE",
    ).sort_index()
    print(
        f"VIX source={URL} rows={len(vix)} first={vix.index[0]:%Y-%m-%d} "
        f"last={vix.index[-1]:%Y-%m-%d} sha256={digest}",
        file=sys.stderr,
    )
    print(
        "Pre-2003 VIX values use a later methodology; 2000 proxy scores "
        "are retrospective only, not a point-in-time trading validation.",
        file=sys.stderr,
    )
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "block", "matured_forecasts", "vix_brier",
        "no_vix_brier", "frequency_brier", "beats_both",
    ))
    forecasts = []
    passes = True
    for cohort, first, market in (
        ("estimated_proxy_2000", "2000-01-01", estimated_market),
        ("actual_etf_2007", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        candidate = quarterly_vix_tail_weights(features, first, "2025-12-01", vix)
        original = quarterly_qqq_tail_weights(features, first, "2025-12-01")
        forecasts.append((cohort, first, market, candidate))
        for block, start, end in BLOCKS:
            months = [
                month for month in candidate.probabilities
                if start <= month <= end and month in candidate.labels
            ]
            if not months or any(month not in original.probabilities for month in months):
                raise ValueError(f"Missing matched matured forecasts in {cohort} {block}")
            actual = np.array([candidate.labels[month] for month in months], dtype=float)
            if any(candidate.labels[month] != original.labels[month] for month in months):
                raise ValueError(f"Unmatched labels in {cohort} {block}")
            vix_brier = float(np.mean(
                (np.array([candidate.probabilities[month] for month in months]) - actual) ** 2
            ))
            old_brier = float(np.mean(
                (np.array([original.probabilities[month] for month in months]) - actual) ** 2
            ))
            frequency_brier = float(np.mean(
                (np.array([candidate.frequencies[month] for month in months]) - actual) ** 2
            ))
            passed = vix_brier < old_brier and vix_brier < frequency_brier
            passes &= passed
            writer.writerow((
                cohort, block, len(months), f"{vix_brier:.10f}",
                f"{old_brier:.10f}", f"{frequency_brier:.10f}", passed,
            ))
    if not passes:
        print("Predictive hypothesis rejected; costed DCA not run.", file=sys.stderr)
        return
    if vix.index[0] < pd.Timestamp("2003-09-22"):
        raise ValueError(
            "2000 costed replay requires contemporaneous VXO before "
            "2003-09-22; reconstructed VIX is not point-in-time."
        )

    writer.writerow((
        "cohort", "portfolio", "paid_krw", "terminal_krw", "xirr",
        "vol", "mdd", "cvar95", "rebalance_sales_krw", "capital_tax_krw",
        "return_gate", "vol_gate", "mdd_gate", "cvar_gate", "all_four_gates",
    ))
    for cohort, first, market, candidate in forecasts:
        results: dict[str, PortfolioResult] = {}
        for name, weights, schedule in (
            ("SPY100", PORTFOLIOS["SPY100"], None),
            ("QQQ100", PORTFOLIOS["QQQ100"], None),
            ("VIX_QUARTER_TAIL", DEFAULT, candidate.schedule),
        ):
            results[name] = run_portfolio_dca(market, PortfolioPlan(
                weights, first, "2025-12-01", monthly_krw=500_000,
                rebalance="sell_rebalance", monthly_weights=schedule,
                transaction_cost=0.001, fx_spread=0.001,
            ))
        spy, qqq = results["SPY100"], results["QQQ100"]
        for name, result in results.items():
            selected = name == "VIX_QUARTER_TAIL"
            gates = (
                result.xirr > qqq.xirr, result.vol < spy.vol,
                result.mdd > spy.mdd, result.cvar95 > spy.cvar95,
            )
            writer.writerow((
                cohort, name, result.paid_krw, result.terminal_krw, result.xirr,
                result.vol, result.mdd, result.cvar95,
                result.rebalance_sale_proceeds_krw, result.capital_gains_tax_krw,
                *(gate if selected else "" for gate in gates),
                all(gates) if selected else "",
            ))


if __name__ == "__main__":
    main()
