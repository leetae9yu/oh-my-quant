"""Descriptive stability and account diagnostics, not additional hypotheses."""

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from omq.research.adaptive_math import EQUITY
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle


@dataclass(frozen=True, slots=True)
class DrawdownEpisode:
    peak: pd.Timestamp
    trough: pd.Timestamp
    end: pd.Timestamp
    drawdown: float
    recovered: bool


def drawdown_episodes(returns: pd.Series, initial_at: pd.Timestamp) -> tuple[DrawdownEpisode, ...]:
    """All benchmark-defined ex-post episodes, with no candidate-dependent dates."""
    peak, trough = initial_at, initial_at
    wealth = high = 1.0
    worst = 0.0
    episodes: list[DrawdownEpisode] = []
    dates = pd.DatetimeIndex(returns.index)
    for when, value in zip(dates, returns.to_numpy(dtype=float), strict=True):
        wealth *= 1 + float(value)
        if wealth >= high:
            if worst < 0:
                episodes.append(DrawdownEpisode(peak, trough, when, worst, True))
            high, peak, trough, worst = wealth, when, when, 0.0
        else:
            drawdown = wealth / high - 1
            if drawdown < worst:
                worst, trough = drawdown, when
    if worst < 0:
        episodes.append(DrawdownEpisode(peak, trough, dates[-1], worst, False))
    return tuple(episodes)


def interval_return(returns: pd.Series, after: pd.Timestamp, through: pd.Timestamp) -> float:
    values = returns[(returns.index > after) & (returns.index <= through)].to_numpy(dtype=float)
    return float(np.expm1(np.log1p(values).sum()))


def rolling_stability(verdicts: pd.DataFrame) -> pd.DataFrame:
    records = []
    rolling = verdicts[~verdicts.full_sample & verdicts.accounting.eq("taxed")].copy()
    if rolling.empty:
        return pd.DataFrame()
    rolling["years"] = [
        (pd.Period(last, freq="M").ordinal - pd.Period(first, freq="M").ordinal + 1) // 12
        for first, last in zip(rolling["first"], rolling["last"], strict=True)
    ]
    for cohort in ("2000-01", "2007-06"):
        panel = rolling[rolling["first"].ge(cohort)]
        for (policy, years), group in panel.groupby(["policy", "years"], sort=True):
            evaluated = group[group.evaluated]
            records.append({
                "cohort": cohort, "policy": policy, "years": years,
                "registered_windows": len(group), "evaluated_windows": len(evaluated),
                "unavailable_windows": len(group) - len(evaluated),
                "strict_goal_windows": int(group.strict_goal.sum()),
                "confirmed_fraction_of_all_windows": float(group.strict_goal.mean()),
                "fraction_among_evaluated": float(evaluated.strict_goal.mean()) if len(evaluated) else float("nan"),
                "median_xirr": float(evaluated.xirr.median()),
                "worst_xirr": float(evaluated.xirr.min()),
                "median_return_margin": float(evaluated.return_margin.median()),
                "worst_return_margin": float(evaluated.return_margin.min()),
                "worst_vol_reduction": float(evaluated.vol_reduction.min()),
                "worst_mdd_improvement": float(evaluated.mdd_improvement.min()),
                "worst_cvar_improvement": float(evaluated.cvar_improvement.min()),
            })
    return pd.DataFrame(records)


def read_returns(path: Path) -> pd.Series:
    frame = pd.read_csv(path, index_col=0)
    index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True)).tz_convert("Asia/Seoul")
    return pd.Series(frame.iloc[:, 0].to_numpy(dtype=float), index=index)


def account_diagnostics(
    directory: Path, records: pd.DataFrame, bundle: AdaptiveMarketBundle,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use completed full taxed accounts, retaining all years and top5 SPY crises."""
    totals, annual, crises = [], [], []
    equity = [name for name in ASSETS if name in EQUITY]
    completed = records[records.full_sample & records.accounting.eq("taxed") & records.status.eq("complete")]
    for cohort, group in completed.groupby("first", sort=True):
        key = f"{cohort}__2025-12__taxed"
        benchmark = read_returns(directory / "SPY" / f"{key}.returns.csv")
        benchmark_cash = pd.read_parquet(directory / "SPY" / f"{key}.cash.parquet")
        episodes = sorted(
            drawdown_episodes(benchmark, pd.Timestamp(benchmark_cash.index[0])),
            key=lambda episode: episode.drawdown,
        )[:5]
        for name in group.policy:
            prefix = directory / str(name) / key
            daily = read_returns(prefix.with_suffix(".returns.csv"))
            weights = pd.read_parquet(prefix.with_suffix(".weights.parquet"))
            cash = pd.read_parquet(prefix.with_suffix(".cash.parquet"))
            executions = pd.read_parquet(prefix.with_suffix(".executions.parquet"))
            capital = weights.sum(axis=1) + cash[
                ["krw_weight", "usd_weight", "receivable_weight", "pending_sales_weight"]
            ].sum(axis=1)
            if not np.allclose(capital.to_numpy(dtype=float), 1, atol=1e-8, rtol=0):
                raise ValueError(f"Account capital weights do not reconcile: {name}/{key}")
            equivalent = weights[equity].sum(axis=1) + 2 * weights.QLD
            trades = executions[executions.kind.isin(["buy", "sell"])]
            notional = np.where(
                trades.kind.eq("buy"), trades.amount_usd - trades.fee_usd,
                trades.amount_usd + trades.fee_usd,
            )
            trade_ns = pd.DatetimeIndex(pd.to_datetime(trades.at_kst, utc=True)).to_numpy(dtype="datetime64[ns]").astype(np.int64)
            fx_positions = np.searchsorted(bundle.native.fx_index, trade_ns, side="right") - 1
            gross_krw = float((notional * bundle.native.fx_values[fx_positions]).sum())
            years = (cash.index[-1] - cash.index[0]).total_seconds() / (86400 * 365.2425)
            warmup = mapped = audited = holds = capped_buys = 0
            policy_path = prefix.with_suffix(".policy.jsonl.gz")
            if policy_path.exists():
                with gzip.open(policy_path, "rt") as stream:
                    for line in stream:
                        audit = json.loads(line)
                        audited += 1
                        warmup += not audit["ready"]
                        if "raw" in audit:
                            qld = ASSETS.index("QLD")
                            mapped += audit["raw"][qld] > 0 and audit["mapped"][qld] == 0
                        elif "action" in audit:
                            holds += audit["action"] == {}
                            capped_buys += "max_buy_krw" in audit["action"]
            totals.append({
                "cohort": cohort, "policy": name, "sessions": len(weights),
                "mean_krw_cash_weight": float(cash.krw_weight.mean()),
                "mean_usd_cash_weight": float(cash.usd_weight.mean()),
                "mean_unsettled_weight": float((cash.receivable_weight + cash.pending_sales_weight).mean()),
                "mean_equity_equivalent": float(equivalent.mean()),
                "max_equity_equivalent": float(equivalent.max()),
                "mean_QLD_weight": float(weights.QLD.mean()),
                "QLD_sessions": int(weights.QLD.gt(0).sum()),
                "raw_target_QLD_mapped_decisions": mapped,
                "mechanical_QLD_restrictions": int((executions.kind.eq("buy_restriction") & executions.ticker.eq("QLD")).sum()),
                "warmup_decisions": warmup, "audited_decisions": audited,
                "hold_actions": holds, "capped_buy_actions": capped_buys,
                "two_sided_traded_notional_krw": gross_krw,
                "annual_two_sided_turnover": gross_krw / float(cash.nav_krw.mean()) / years,
                "krw_to_usd_events": int(executions.kind.eq("krw_to_usd").sum()),
                "usd_to_krw_events": int(executions.kind.eq("usd_to_krw").sum()),
            })
            labels = pd.DatetimeIndex(daily.index).tz_convert("America/New_York").year
            for year, values in daily.groupby(labels):
                annual.append({
                    "cohort": cohort, "policy": name, "year": year,
                    "net_twr": float(np.expm1(np.log1p(values.to_numpy(dtype=float)).sum())),
                })
            for episode in episodes:
                downside = interval_return(daily, episode.peak, episode.trough)
                rebound = interval_return(daily, episode.trough, episode.end)
                reference_rebound = interval_return(benchmark, episode.trough, episode.end)
                crises.append({
                    "cohort": cohort, "policy": name, "peak_kst": str(episode.peak),
                    "trough_kst": str(episode.trough), "end_kst": str(episode.end),
                    "SPY_episode_drawdown": episode.drawdown, "SPY_recovered": episode.recovered,
                    "drawdown_interval_return": downside, "rebound_interval_return": rebound,
                    "SPY_rebound_return": reference_rebound,
                    "rebound_capture": rebound / reference_rebound if reference_rebound > 0 else float("nan"),
                    "selection": "ex_post_top_five_SPY_KRW_drawdowns",
                })
    return pd.DataFrame(totals), pd.DataFrame(annual), pd.DataFrame(crises)
