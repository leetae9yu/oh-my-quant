"""Costed 2026 holdout for historical, unchanged ETF allocation policies.

Usage: uv run python -m scripts.check_2026_forward
Uses actual Nasdaq ETF closes and dated distributions with local Compustat FX.
The 2026 close is observed; the price and currency conversion are still
closing-price/FX-quote approximations, not executable broker fills.
"""

import argparse
import csv
import sys
from typing import cast
import pandas as pd

from omq.data import sources
from omq.data.forward_market import observed_forward_fx, require_complete_fx, tail_returns
from omq.data.nasdaq_tail import TICKERS, collect_tail
from omq.data.wrds_conn import connect
from omq.engine.portfolio_dca import (
    PortfolioPlan, PortfolioResult, make_market, run_portfolio_dca,
    strict_spy_qqq_gates,
)
from omq.strategies.horizon_models import (
    monthly_horizon_weights,
    qqq_hurdle_schedule,
    qqq_skill_gate_schedule,
    rate_shock_guard,
)
from omq.strategies.risk_switch import OFFENSIVE
from omq.strategies.spread_model import monthly_spread_weights
from omq.strategies.training_data import RidgePanel, monthly_samples


def _weighted_bil(schedule: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        month: target if len(target) > 1 else {
            next(iter(target)): 0.9, "BIL": 0.1,
        }
        for month, target in schedule.items()
    }


if __name__ == "__main__":
    from scripts.run_portfolio_backtests import (
        PERMNOS, PORTFOLIOS, distributions, etf_frame, usdkrw,
    )
    from scripts.run_ridge_baseline import features
    from scripts.run_taxed_dotcom_benchmarks import (
        pay_dates as estimated_pay_dates,
        price as estimated_price,
        total as estimated_total,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument(
        "--last-month", default="2026-08",
        help="Completed US month YYYY-MM; require FX through all settlement and pay dates",
    )
    args = parser.parse_args()
    last_month = str(pd.Timestamp(cast(str, args.last_month) + "-01").date())
    last_us = pd.Timestamp("2025-12-31")
    end = pd.Timestamp(last_month) + pd.offsets.MonthEnd(0)
    tail = collect_tail("2025-12-01", str(end.date()))
    with connect() as db:
        raw_fx = sources.compustat_fx(db, ("USD", "KRW"), "2025-12-01")
    current_fx = observed_forward_fx(usdkrw, raw_fx)
    require_complete_fx(
        tail, pd.Timestamp(last_month),
        pd.DatetimeIndex(current_fx.index).tz_convert("America/New_York")
        .tz_localize(None).normalize(),
    )
    new_price, new_total, new_payments = tail_returns(tail, last_us)
    closes = features.usd_returns.index.append(new_total.index)
    fx = current_fx.reindex(current_fx.index.union(closes)).sort_index().ffill().reindex(closes)
    if fx.loc[new_total.index].isna().any():
        raise ValueError("No Compustat FX quote for the requested month")
    new_krw = new_total.add(1).mul(fx.pct_change().loc[new_total.index].add(1), axis=0).sub(1)
    extended = RidgePanel(
        pd.concat([features.usd_returns, new_total]),
        pd.concat([features.krw_returns, new_krw]),
        fx, features.rates,
    )
    observed_payments = {
        ticker: pd.concat([
            distributions.loc[
                distributions["permno"] == permno, ["ex_date", "pay_date"]
            ], new_payments[ticker],
        ], ignore_index=True)
        for ticker, permno in PERMNOS.items()
    }
    observed_market = make_market(
        pd.concat([etf_frame("retx"), new_price]),
        pd.concat([etf_frame("ret"), new_total]),
        current_fx, observed_payments,
    )
    proxy_payments = {
        ticker: pd.concat([estimated_pay_dates[ticker], new_payments[ticker]], ignore_index=True)
        for ticker in TICKERS
    }
    proxy_market = make_market(
        pd.concat([estimated_price, new_price]),
        pd.concat([estimated_total, new_total]),
        current_fx, proxy_payments,
    )
    writer = csv.writer(sys.stdout)
    writer.writerow((
        "cohort", "evaluation", "portfolio", "paid_krw", "terminal_krw",
        "after_tax_krw_xirr", "krw_vol", "krw_mdd", "krw_cvar95",
        "new_months_in_bil", "new_months_in_gld",
        "beats_qqq_xirr", "below_spy_vol", "below_spy_mdd",
        "below_spy_cvar95", "strict_all_four",
    ))
    for cohort, first, market in (
        ("estimated_2000", "2000-01-01", proxy_market),
        ("real_etf_2007", "2007-06-01", observed_market),
    ):
        horizon = monthly_horizon_weights(extended, first, last_month)
        hurdle = _weighted_bil(qqq_hurdle_schedule(horizon))
        skill = _weighted_bil(qqq_skill_gate_schedule(
            horizon, monthly_samples(extended, first, last_month, horizon_months=12)
        ))
        rate_guard = rate_shock_guard(horizon, extended, hurdle)
        spread = monthly_spread_weights(extended, first, last_month).schedule
        policies = {
            "SPY100": (PORTFOLIOS["SPY100"], None),
            "QQQ100": (PORTFOLIOS["QQQ100"], None),
            "QQQ90_BIL10": ({"QQQ": 0.9, "BIL": 0.1}, None),
            "QQQ_HURDLE_BIL10": (OFFENSIVE, hurdle),
            "QQQ_RATE_GUARD_BIL10": (OFFENSIVE, rate_guard),
            "QQQ_SKILL_GATE_BIL10": (OFFENSIVE, skill),
            "GLD_QQQ_SPREAD_HGB": ({"QQQ": 1.0}, spread),
        }
        results: dict[tuple[str, str], PortfolioResult] = {}
        rows: list[tuple[str, str, PortfolioResult, int, int]] = []
        for policy, (weights, schedule) in policies.items():
            new_targets = (
                [target for month, target in schedule.items() if month >= "2026-01"]
                if schedule is not None else []
            )
            bil_months = sum(target.get("BIL", 0.0) >= 0.99 for target in new_targets)
            gold_months = sum(target.get("GLD", 0.0) > 0.5 for target in new_targets)
            for evaluation, begin, account in (
                ("extended_full_history", first, market),
                ("2026_new_contributions", "2026-01-01", observed_market),
            ):
                outcome = run_portfolio_dca(account, PortfolioPlan(
                    weights, begin, last_month, monthly_krw=500_000,
                    rebalance="sell_rebalance", monthly_weights=schedule,
                    transaction_cost=0.001, fx_spread=0.001,
                ))
                results[(evaluation, policy)] = outcome
                rows.append((evaluation, policy, outcome, bil_months, gold_months))
        strict_by_evaluation: dict[str, list[str]] = {}
        for evaluation, policy, outcome, bil_months, gold_months in rows:
            spy = results[(evaluation, "SPY100")]
            qqq = results[(evaluation, "QQQ100")]
            gates = strict_spy_qqq_gates(outcome, spy, qqq)
            if all(gates):
                strict_by_evaluation.setdefault(evaluation, []).append(policy)
            writer.writerow((
                cohort, evaluation, policy, outcome.paid_krw,
                outcome.terminal_krw, outcome.xirr, outcome.vol,
                outcome.mdd, outcome.cvar95, bil_months, gold_months,
                *gates, all(gates),
            ))
        for evaluation in ("extended_full_history", "2026_new_contributions"):
            print(
                f"STRICT {cohort} {evaluation} "
                f"{strict_by_evaluation.get(evaluation, [])}; "
                "mechanical snapshot only, not independent validation",
                file=sys.stderr,
            )
