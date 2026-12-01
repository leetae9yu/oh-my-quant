"""Multi-indicator routing: correlation diagnostics, causal Brier screen, routed DCA gates.

Usage: uv run python scripts/run_routing_multi.py [--screen-only]
Design fixed in research/routing_multi/README.md before the first run. Reads local licensed
data (never written to research/): long_history, frb_rates_monthly, lbma_gold_pm, the
valuation CAPE panel and the ETF/FX panels. Writes aggregated tables and charts only.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioMarket, PortfolioPlan, run_portfolio_dca
from omq.research.indicator_screen import (
    EVENT_SESSIONS,
    brier,
    causal_forecasts,
    correlation_clusters,
    forward_drawdown_event,
    hysteresis,
    month_end_positions,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "routing_multi"
TRAIN_FROM = pd.Period("1973-01", "M")
DISCOVERY = (pd.Period("1985-01", "M"), pd.Period("1999-12", "M"))
BLOCK_A = (pd.Period("2000-01", "M"), pd.Period("2012-12", "M"))
BLOCK_B = (pd.Period("2013-01", "M"), pd.Period("2025-09", "M"))
LAG_MONTHS = 4
CLUSTER_ABS_SPEARMAN = 0.7
ON_MULTIPLE = 1.5
BASELINE = "trend_200"
INDICATORS = ("vol_63", "dd_252", "mom_12_1", "trend_200", "term", "rate_shock",
              "baa_spread", "sb_corr", "gold_trend", "log_cape")
LAST_MONTH = "2025-12-01"
DEFENSIVE = {"GLD": 0.5, "BIL": 0.5}


def daily_inputs() -> pd.DataFrame:
    table = pd.read_parquet(ROOT / "data/raw/long_history.parquet").set_index("day").sort_index()
    days = pd.DatetimeIndex(table.index)
    ust = pd.read_parquet(ROOT / "data/raw/treasury_yields.parquet").set_index("date")[["3 Mo", "10 Yr"]]
    rates = table[["dtb3", "dgs10"]].astype(float)
    # FRB daily yields end 2025-02-11; Treasury.gov daily par yields continue them.
    tail = ust.rename(columns={"3 Mo": "dtb3", "10 Yr": "dgs10"}).reindex(days)
    rates = rates.combine_first(tail.loc[tail.index > rates["dgs10"].last_valid_index()]).ffill() / 100
    gold = pd.read_parquet(ROOT / "data/raw/lbma_gold_pm.parquet").set_index("date")["usd"]
    gold = gold.reindex(gold.index.union(days)).ffill().reindex(days)
    return pd.DataFrame({
        "nasdaq": np.log1p(table["nasdaq_ret"].astype(float)),
        "market": np.log1p(table["market_ret"].astype(float)),
        "bill": rates["dtb3"], "ten": rates["dgs10"], "gold": gold,
    }, index=days)


def month_end_indicators(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    ends = month_end_positions(pd.DatetimeIndex(daily.index))
    level = daily["nasdaq"].cumsum()
    ten = daily["ten"]
    weekly = daily[["market"]].assign(dten=ten.diff()).resample("W-FRI").sum()
    sb = weekly["market"].rolling(52, min_periods=40).corr(weekly["dten"])
    sb_daily = sb.reindex(sb.index.union(daily.index)).ffill().reindex(daily.index)
    by_day = pd.DataFrame({
        "vol_63": daily["nasdaq"].rolling(63, min_periods=63).std() * np.sqrt(252),
        "dd_252": np.exp(level - level.rolling(252, min_periods=252).max()) - 1,
        "mom_12_1": level.shift(21) - level.shift(252),
        "trend_200": level.transform(np.exp) / level.transform(np.exp).rolling(200, min_periods=200).mean() - 1,
        "term": ten - daily["bill"],
        "rate_shock": ten - ten.shift(63),
        "sb_corr": sb_daily,
        "gold_trend": np.log(daily["gold"]) - np.log(daily["gold"].shift(126)),
    })
    x = by_day.iloc[ends.to_numpy()].set_axis(ends.index)
    frb = pd.read_parquet(ROOT / "data/raw/frb_rates_monthly.parquet").set_index("date")
    frb = frb.set_axis(pd.DatetimeIndex(frb.index).to_period("M"))
    # Monthly Baa averages publish early the next month: use last month's value at month-end t.
    x["baa_spread"] = ((frb["baa"] - frb["gs10"]) / 100).shift(1).reindex(x.index)
    cape = pd.read_parquet(ROOT / "data/processed/valuation/spx_index_month.parquet").set_index("date")["cape"]
    x["log_cape"] = cape.transform(np.log).set_axis(pd.DatetimeIndex(cape.index).to_period("M")).reindex(x.index)
    event = forward_drawdown_event(daily["nasdaq"].to_numpy(), ends, EVENT_SESSIONS)
    return x[list(INDICATORS)], event


def window[T: (pd.Series, pd.DataFrame)](frame: T, bounds: tuple[pd.Period, pd.Period]) -> T:
    return frame.loc[(frame.index >= bounds[0]) & (frame.index <= bounds[1])]


def asset_correlations(x: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Descriptive: Spearman of each indicator with the next 1 and 3 months of Nasdaq return."""
    ends = month_end_positions(pd.DatetimeIndex(daily.index))
    level = daily["nasdaq"].cumsum().to_numpy()
    rows = []
    for months in (1, 3):
        ahead = np.full(len(ends), np.nan)
        pos = ends.to_numpy()
        ahead[:-months] = level[pos[months:]] - level[pos[:-months]]
        fwd = pd.Series(ahead, index=ends.index).reindex(x.index)
        for bounds, label in ((DISCOVERY, "1985-1999"), ((BLOCK_A[0], BLOCK_B[1]), "2000-2025")):
            for col in x.columns:
                pair = pd.DataFrame({"x": window(x[col], bounds), "y": window(fwd, bounds)}).dropna()
                rows.append({"indicator": col, "period": label, "horizon_m": months,
                             "spearman_with_fwd_nasdaq": pair["x"].corr(pair["y"], method="spearman"),
                             "n": len(pair)})
    return pd.DataFrame(rows)


def screen(x: pd.DataFrame, event: pd.Series) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    forecasts = {col: causal_forecasts(x[col].loc[x.index >= TRAIN_FROM], event, DISCOVERY[0], LAG_MONTHS)
                 for col in x.columns}
    base = forecasts[BASELINE]["model"]
    rows = []
    for col, f in forecasts.items():
        row: dict[str, object] = {"indicator": col}
        ok = True
        for label, bounds in (("disc", DISCOVERY), ("valA", BLOCK_A), ("valB", BLOCK_B)):
            fw = window(f, bounds)
            b_model = brier(fw["model"], fw["event"])
            b_freq = brier(fw["frequency"], fw["event"])
            b_base = brier(window(base, bounds).reindex(fw.index), fw["event"])
            row |= {f"{label}_n": int(fw["event"].notna().sum()), f"{label}_events": float(fw["event"].sum()),
                    f"{label}_brier": b_model, f"{label}_brier_freq": b_freq, f"{label}_brier_trend": b_base}
            beats = b_model < b_freq and (col == BASELINE or b_model < b_base)
            row[f"{label}_beats"] = beats
            ok = ok and beats
        row["passes_all"] = ok
        rows.append(row)
    return pd.DataFrame(rows), forecasts


def router_flags(forecasts: dict[str, pd.DataFrame], chosen: list[str]) -> dict[str, pd.Series]:
    months = pd.period_range(BLOCK_A[0], pd.Period(LAST_MONTH[:7], "M"), freq="M")
    freq = forecasts[chosen[0]]["frequency"].reindex(months).ffill()
    probs = pd.DataFrame({c: forecasts[c]["model"].reindex(months).ffill() for c in chosen})
    flags = {"R_avg": hysteresis(probs.mean(axis=1), freq * ON_MULTIPLE, freq)}
    if len(chosen) > 1:
        votes = probs.gt(freq * ON_MULTIPLE, axis=0).sum(axis=1)
        flags["R_vote"] = votes > len(chosen) / 2
    trend = forecasts[BASELINE]
    flags["REF_trend200"] = hysteresis(trend["model"].reindex(months).ffill(), freq * ON_MULTIPLE, freq)
    return flags


def schedule(flags: pd.Series, first: str, last: str) -> dict[str, dict[str, float]]:
    """Month-end t signal applies to funding in month t+1 (bought at the next US close)."""
    bear_signals = {str(month) for month, on in flags.items() if on}
    out = {}
    for month in pd.period_range(first[:7], last[:7], freq="M"):
        bear = str(month - 1) in bear_signals
        out[f"{month:%Y-%m}"] = dict(DEFENSIVE) if bear else {"QQQ": 1.0}
    return out


COHORTS: dict[str, tuple[str, PortfolioMarket]] = {}


def _markets() -> dict[str, tuple[str, PortfolioMarket]]:
    if not COHORTS:
        from scripts.run_portfolio_backtests import MARKETS
        from scripts.run_taxed_dotcom_benchmarks import market as estimated
        COHORTS.update({"estimated_2000": ("2000-01-01", estimated),
                        "actual_2007": ("2007-06-01", MARKETS["after_tax_real_etf"])})
    return COHORTS


def _costs() -> tuple[float, float]:
    import yaml
    costs = yaml.safe_load((ROOT / "configs/universe.yaml").read_text())["investor"]["costs"]
    return float(costs["fx_spread"]), 0.001


Job = tuple[str, str, str, str, tuple[tuple[str, tuple[tuple[str, float], ...]], ...] | None]


def _run(job: Job) -> tuple[Job, tuple[float, float, float, float, float]]:
    cohort, first, last, name, frozen = job
    fx, cost = _costs()
    market = _markets()[cohort][1]
    base = PortfolioPlan({"QQQ": 1.0}, first, last, transaction_cost=cost, fx_spread=fx)
    if frozen is None:
        plan = replace(base, weights={name: 1.0})
    else:
        monthly = {m: dict(w) for m, w in frozen}
        plan = replace(base, weights=monthly[first[:7]], monthly_weights=monthly,
                       rebalance="sell_rebalance", sell_band=0.10, harvest_exemption=True)
    r = run_portfolio_dca(market, plan)
    bear = 0.0 if frozen is None else float(np.mean([("QQQ" not in dict(w)) for _, w in frozen]))
    return job, (r.xirr, r.vol, r.mdd, r.cvar95, bear)


def windows(first: str) -> list[tuple[str, str, str]]:
    out = [("full", first, LAST_MONTH)]
    last = pd.Timestamp(LAST_MONTH)
    for years in (10, 15):
        for start in pd.date_range(first, last - pd.DateOffset(months=12 * years - 1), freq="MS"):
            end = start + pd.DateOffset(months=12 * years - 1)
            out.append((f"{years}y", str(start.date()), str(end.date())))
    return out


def backtest(flags: dict[str, pd.Series]) -> pd.DataFrame:
    jobs: list[Job] = []
    for cohort, (first, _) in _markets().items():
        for horizon, a, b in windows(first):
            jobs += [(cohort, a, b, "SPY", None), (cohort, a, b, "QQQ", None)]
            for name, f in flags.items():
                frozen = tuple((m, tuple(w.items())) for m, w in schedule(f, a, b).items())
                jobs.append((cohort, a, b, name, frozen))
    # Two workers keep the shared 4-core host below the user's 95% CPU cap.
    with ProcessPoolExecutor(max_workers=2) as pool:
        done = dict(pool.map(_run, jobs, chunksize=8))
    rows = []
    for (cohort, a, b, name, frozen), (xirr, vol, mdd, cvar, bear) in done.items():
        if frozen is None:
            continue
        spy = done[(cohort, a, b, "SPY", None)]
        qqq = done[(cohort, a, b, "QQQ", None)]
        gates = (xirr > qqq[0], vol < spy[1], mdd > spy[2], cvar > spy[3])
        horizon = "full" if (a, b) == (_markets()[cohort][0], LAST_MONTH) else f"{(pd.Timestamp(b).year - pd.Timestamp(a).year + 1)}y"
        rows.append({"cohort": cohort, "horizon": horizon, "first": a[:7], "last": b[:7], "router": name,
                     "xirr": xirr, "qqq_xirr": qqq[0], "vol": vol, "spy_vol": spy[1], "mdd": mdd,
                     "spy_mdd": spy[2], "cvar95": cvar, "spy_cvar95": spy[3], "bear_share": bear,
                     "beats_qqq": gates[0], "vol_ok": gates[1], "mdd_ok": gates[2], "cvar_ok": gates[3],
                     "strict": all(gates)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily = daily_inputs()
    x, event = month_end_indicators(daily)
    disc = window(x, DISCOVERY)
    level_corr = disc.corr(method="spearman")
    level_corr.round(3).to_csv(OUT / "indicator_correlation_1985_1999.csv")
    asset_correlations(x, daily).to_csv(OUT / "indicator_asset_correlation.csv", index=False, float_format="%.4f")

    table, forecasts = screen(x, event)
    clusters = correlation_clusters(disc, CLUSTER_ABS_SPEARMAN)
    table["cluster"] = [next(i for i, g in enumerate(clusters) if c in g) for c in table["indicator"]]
    table["cluster_keep"] = False
    for g in clusters:
        best = table.loc[table["indicator"].isin(g)].sort_values("disc_brier").iloc[0]["indicator"]
        table.loc[table["indicator"] == best, "cluster_keep"] = True
    table["selected"] = table["passes_all"] & table["cluster_keep"]
    table.to_csv(OUT / "indicator_screen.csv", index=False, float_format="%.5f")
    monthly = x.join(event.rename("event_63d_dd15"))
    monthly = monthly.loc[monthly.index >= TRAIN_FROM]
    monthly.index = pd.PeriodIndex(monthly.index).to_timestamp(how="end").normalize()
    monthly.index.name = "month_end"
    monthly.round(5).to_csv(OUT / "indicator_monthly.csv")
    show = ["indicator", "cluster", "disc_brier", "disc_brier_freq", "disc_brier_trend", "valA_brier",
            "valA_brier_freq", "valA_brier_trend", "valB_brier", "valB_brier_freq", "valB_brier_trend",
            "passes_all", "cluster_keep", "selected"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table[show].round(4).to_string(index=False))
        print("clusters:", clusters)
        print("events disc/A/B:", table.iloc[0][["disc_events", "valA_events", "valB_events"]].to_dict())
    chosen = table.loc[table["selected"], "indicator"].tolist()
    if not chosen:
        print("No indicator passed the pre-registered screen; routing and DCA not run.")
        return
    if "--screen-only" in sys.argv:
        print("selected:", chosen)
        return
    flags = router_flags(forecasts, chosen)
    pd.DataFrame(flags).astype(int).rename_axis("signal_month_end").to_csv(OUT / "router_flags.csv")
    results = backtest(flags)
    results.to_csv(OUT / "routing_backtest.csv", index=False, float_format="%.6f")
    summary = results.groupby(["cohort", "horizon", "router"]).agg(
        windows=("strict", "size"), strict_rate=("strict", "mean"), beats_qqq_rate=("beats_qqq", "mean"),
        vol_ok=("vol_ok", "mean"), mdd_ok=("mdd_ok", "mean"), cvar_ok=("cvar_ok", "mean"),
        median_xirr_minus_qqq_pp=("xirr", lambda s: 100 * float(np.median(s - results.loc[s.index, "qqq_xirr"]))),
        mean_bear_share=("bear_share", "mean")).reset_index()
    summary.to_csv(OUT / "routing_summary.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
