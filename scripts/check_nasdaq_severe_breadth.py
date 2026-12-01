"""Test predeclared 21-day severe-loss spread in Nasdaq top-500 shares.

Usage: uv run python -m scripts.check_nasdaq_severe_breadth
Warning: at least 25% of the prior-month top-500's complete 21-session
histories lost at least 10% USD. Subsequent 63-day QQQ drawdown labels and
all model calibrations are historical diagnostics, not forward evidence.
"""

import csv
import sys

import numpy as np
import pandas as pd

from omq.data.wrds_conn import connect, query
from omq.engine.portfolio_dca import (
    PortfolioPlan, Rebalance, run_portfolio_dca, strict_spy_qqq_gates,
)
from omq.strategies.nasdaq_breadth import monthly_nasdaq_breadth, severe_warning
from scripts.check_nasdaq_breadth import SQL
from scripts.run_portfolio_backtests import MARKETS
from scripts.run_taxed_dotcom_benchmarks import market as proxy_market
from scripts.run_taxed_dotcom_benchmarks import total


def main() -> None:
    """Require the existing as-of top-500 coverage before evaluating labels."""
    with connect() as db:
        breadth = query(db, SQL)
    if len(breadth) != 312:
        raise ValueError(f"Expected 312 prior Nasdaq close months, got {len(breadth)}")
    print(
        f"SOURCE months={len(breadth)} first={breadth.iloc[0]['session']} "
        f"last={breadth.iloc[-1]['session']} "
        f"min_complete={breadth['complete'].min()} "
        f"low_coverage={int((breadth['complete'] < 475).sum())}",
        file=sys.stderr,
    )
    if (breadth["complete"] < 475).any():
        raise ValueError("Source coverage below fixed 475/500 gate")
    severe = breadth.set_index(
        pd.to_datetime(breadth["session"]).dt.strftime("%Y-%m")
    )
    if not severe.index.is_unique:
        raise ValueError("Duplicate Nasdaq calendar month")
    schedules: dict[str, dict[str, dict[str, float]]] = {}
    passes: dict[str, bool] = {}
    for cohort, first in (("estimated_2000", "2000-01-01"), ("actual_2007", "2007-06-01")):
        months = monthly_nasdaq_breadth(total["QQQ"], breadth, first, "2025-12-01")
        keys = list(months)
        warnings = {}
        for key in keys:
            previous = f"{pd.Timestamp(key) - pd.DateOffset(months=1):%Y-%m}"
            counts = severe.loc[
                [previous], ["severe_losers", "complete"]
            ].to_numpy(dtype=int)[0]
            warnings[key] = severe_warning(int(counts[0]), int(counts[1]))
        schedules[cohort] = {
            key: ({"BIL": 1.0} if warning else {"QQQ": 1.0})
            for key, warning in warnings.items()
        }
        passes[cohort] = True
        for block, start, end in (
            ("development_2016_2020", "2016-01", "2020-12"),
            ("retrospective_2021_2025", "2021-01", "2025-12"),
        ):
            predictions: list[tuple[float, float, float, float, float]] = []
            alarms = 0
            for i, key in enumerate(keys):
                now = months[key]
                if not start <= key <= end or now.loss_event is None:
                    continue
                if now.price_trend is None:
                    continue
                mature = []
                for past in keys[:i]:
                    prior = months[past]
                    if prior.label_end is not None and prior.label_end < now.funding:
                        mature.append(past)
                if len(mature) < 24:
                    continue
                warning = warnings[key]
                frequency = (
                    sum(bool(months[past].loss_event) for past in mature) + 1
                ) / (len(mature) + 2)
                trend_group = [
                    past for past in mature
                    if months[past].price_trend is now.price_trend
                ]
                trend = (
                    sum(bool(months[past].loss_event) for past in trend_group) + 1
                ) / (len(trend_group) + 2)
                group = [past for past in mature if warnings[past] is warning]
                standalone = (
                    sum(bool(months[past].loss_event) for past in group) + 1
                ) / (len(group) + 2)
                intersection = [
                    past for past in group
                    if months[past].price_trend is now.price_trend
                ]
                combined = (
                    sum(bool(months[past].loss_event) for past in intersection) + 10 * trend
                ) / (len(intersection) + 10)
                predictions.append((
                    float(now.loss_event), frequency, trend, standalone, combined,
                ))
                alarms += warning
            if not predictions:
                raise ValueError(f"No matured {cohort} {block} predictions")
            scored = np.array(predictions)
            brier = np.mean((scored[:, 1:] - scored[:, :1]) ** 2, axis=0)
            adds_information = brier[2] < min(brier[:2]) and brier[3] < brier[1]
            passes[cohort] = passes[cohort] and bool(adds_information)
            print(
                f"RESULT {cohort} {block} "
                f"n={len(scored)} events={int(scored[:, 0].sum())} alarms={alarms} "
                f"frequency={brier[0]:.7f} trend200={brier[1]:.7f} "
                f"severe={brier[2]:.7f} severe_plus_trend={brier[3]:.7f} "
                f"adds_information={adds_information}",
                file=sys.stderr,
            )
    if not all(passes.values()):
        print("ALLOCATION_NOT_TESTED predictive gate failed", file=sys.stderr)
        return

    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "mode", "xirr", "vol", "mdd", "cvar95", "warning_months",
        "interim_sales_krw", "beats_qqq_xirr", "below_spy_vol", "below_spy_mdd",
        "below_spy_cvar95", "strict_all_four",
    ))
    modes: tuple[tuple[str, Rebalance], ...] = (
        ("BUY_ONLY", "buy_underweight"), ("MONTHLY_SELL", "sell_rebalance"),
    )
    for cohort, first, market in (
        ("estimated_2000", "2000-01-01", proxy_market),
        ("actual_2007", "2007-06-01", MARKETS["after_tax_real_etf"]),
    ):
        schedule = schedules[cohort]
        alarms = [month for month, weights in schedule.items() if "BIL" in weights]
        for crisis in ("2000", "2008", "2020", "2022"):
            print(
                f"ALERTS {cohort} {crisis} "
                f"{[month for month in alarms if month.startswith(crisis)]}",
                file=sys.stderr,
            )
        controls = {
            ticker: run_portfolio_dca(market, PortfolioPlan(
                {ticker: 1.0}, first, "2025-12-01",
                monthly_krw=500_000, transaction_cost=0.001, fx_spread=0.001,
            ))
            for ticker in ("SPY", "QQQ")
        }
        for mode_name, mode in modes:
            result = run_portfolio_dca(market, PortfolioPlan(
                {"QQQ": 1.0}, first, "2025-12-01", monthly_krw=500_000,
                rebalance=mode, monthly_weights=schedule,
                transaction_cost=0.001, fx_spread=0.001,
            ))
            spy, qqq = controls["SPY"], controls["QQQ"]
            gates = strict_spy_qqq_gates(result, spy, qqq)
            writer.writerow((
                cohort, mode_name, result.xirr, result.vol, result.mdd,
                result.cvar95, len(alarms), result.rebalance_sale_proceeds_krw,
                *gates, all(gates),
            ))
            print(
                f"ALLOCATION {cohort} {mode_name} "
                f"xirr={result.xirr:.6%} vs_qqq={qqq.xirr:.6%} "
                f"vol={result.vol:.6%} vs_spy={spy.vol:.6%} "
                f"mdd={result.mdd:.6%} vs_spy={spy.mdd:.6%} "
                f"cvar={result.cvar95:.6%} vs_spy={spy.cvar95:.6%} "
                f"gates={gates}",
                file=sys.stderr,
            )
    print(
        "RESULT_SCOPE Retrospective after-tax KRW DCA, 500k monthly and 0.1% "
        "trading/FX on each side, 2000 bond distributions estimated; neither "
        "2021-2025 nor an existing 2026 window is independent forward evidence.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
