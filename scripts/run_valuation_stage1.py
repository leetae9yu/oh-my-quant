"""Stage 1: does point-in-time valuation predict long-horizon equity excess returns?

Usage: uv run python scripts/run_valuation_stage1.py
Reads data/processed/valuation/* (build_valuation.py), data/raw/{crsp_msf,frb_rates_monthly,
treasury_yields,bls_cpi_u} and data/processed/returns_{usd,krw}.parquet. Writes aggregated
results to research/valuation/. Predictors, horizons, samples and the pass rule were fixed
before the first run (research/valuation/README.md).
"""
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from omq.research.valuation_predictability import (
    bootstrap_null_p,
    forward_log_sum,
    forward_max_drawdown,
    holm,
    ols_newey_west,
    oos_r2,
)

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "data" / "processed" / "valuation"
OUT = ROOT / "research" / "valuation"
DISCOVERY = (pd.Period("1972-01", "M"), pd.Period("1999-12", "M"))
VALIDATION = (pd.Period("2000-01", "M"), pd.Period("2025-12", "M"))
HORIZONS = (12, 36, 60)
DRAWDOWN_H = 12
DRAWS = 2000
ALPHA = 0.05
TOP_N = 500
MIN_DISCOVERY_MONTHS = 120
NASDAQ_MIN_COVERAGE = 0.9
EXPECTED_SIGN = {"P1_log_cape": -1, "P2_top500_ep": 1, "P3_erp": 1, "P4_nasdaq_rel_ep": 1}


def by_month[T: (pd.Series, pd.DataFrame)](s: T) -> T:
    return s.set_axis(pd.DatetimeIndex(s.index).to_period("M"))


def crsp_monthly_returns() -> pd.DataFrame:
    """Cap-weighted monthly total returns, weights = previous month-end market cap."""
    cols = ["permno", "date", "mthret", "mthcap", "primaryexch", "sharetype", "securitysubtype"]
    files = sorted((ROOT / "data/raw/crsp_msf").glob("*.parquet"))
    msf = pd.concat(pd.read_parquet(p, columns=cols) for p in files)
    msf = msf.loc[(msf["sharetype"] == "NS") & (msf["securitysubtype"] == "COM")
                  & msf["primaryexch"].isin(["N", "A", "Q"])].sort_values(["permno", "date"])
    stamp = msf["date"].dt.year * 12 + msf["date"].dt.month
    msf["month"] = pd.DatetimeIndex(msf["date"]).to_period("M")
    msf["w"] = msf.groupby("permno")["mthcap"].shift(1)
    contiguous = (stamp - stamp.groupby(msf["permno"]).shift(1)).eq(1)
    msf = msf.loc[contiguous & (msf["w"] > 0) & msf["mthret"].notna()]
    msf["rank"] = msf.groupby("month")["w"].rank(ascending=False, method="first")

    def value_weighted(frame: pd.DataFrame) -> pd.Series:
        weighted = (frame["mthret"] * frame["w"]).groupby(frame["month"]).sum()
        return weighted / frame.groupby("month")["w"].sum()

    return pd.DataFrame({
        "market": value_weighted(msf),
        "top500": value_weighted(msf.loc[msf["rank"] <= TOP_N]),
        "nasdaq": value_weighted(msf.loc[msf["primaryexch"] == "Q"]),
    })


def monthly_rates() -> pd.DataFrame:
    """Decimal yields: FRB H.15 monthly averages through 2025-01, Treasury.gov averages after."""
    frb = pd.read_parquet(ROOT / "data/raw/frb_rates_monthly.parquet").dropna(subset=["tb3ms", "gs10"])
    frb = by_month(frb.set_index("date")[["tb3ms", "gs10"]])
    ust = pd.read_parquet(ROOT / "data/raw/treasury_yields.parquet").set_index("date")[["3 Mo", "10 Yr"]]
    ust = by_month(ust.resample("ME").mean().rename(columns={"3 Mo": "tb3ms", "10 Yr": "gs10"}))
    return pd.concat([frb, ust.loc[ust.index > frb.index.max()]]) / 100


def etf_monthly() -> pd.DataFrame:
    """SPY/QQQ/cash-sleeve monthly total returns in USD and KRW by US session month."""
    def monthly(path: str) -> pd.DataFrame:
        df = pd.read_parquet(ROOT / path)
        us_day = pd.DatetimeIndex(df.index).tz_convert("America/New_York").tz_localize(None)
        return (1 + df).groupby(us_day.to_period("M")).prod() - 1

    usd, krw = monthly("data/processed/returns_usd.parquet"), monthly("data/processed/returns_krw.parquet")
    return pd.DataFrame({"spy_usd": usd["SPX"], "qqq_usd": usd["NDX"], "cash_usd": usd["CASH"],
                         "spy_krw": krw["SPX"], "qqq_krw": krw["NDX"]})


def predictors(rates: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    spx = pd.read_parquet(VAL / "spx_index_month.parquet").set_index("date")
    agg = pd.read_parquet(VAL / "aggregate_month.parquet")
    top = agg.loc[agg["universe"] == "us_top500"].set_index("date")
    nas = agg.loc[agg["universe"] == "nasdaq_all"].set_index("date")
    cpi = pd.read_parquet(ROOT / "data/raw/bls_cpi_u.parquet")
    cpi = by_month(cpi.set_index("date")["cpi"])
    # CPI for month m is published mid-month m+1, so it is known at the end of m+1.
    inflation_known = (cpi / cpi.shift(12) - 1).shift(1)
    frame = pd.DataFrame({
        "P1_log_cape": np.log(by_month(spx["cape"])),
        "P2_top500_ep": by_month(top["ep"]),
        "P4_nasdaq_rel_ep": by_month(nas["ep"]) - by_month(top["ep"]),
    })
    real_10y = rates["gs10"].reindex(frame.index) - inflation_known.reindex(frame.index)
    frame["P3_erp"] = frame["P2_top500_ep"] - real_10y
    return frame[list(EXPECTED_SIGN)], by_month(nas["ep_coverage"])


@dataclass(frozen=True, slots=True)
class Test:
    predictor: str
    target: str
    horizon: int


def log_inputs(returns: pd.DataFrame, rates: pd.DataFrame, etf: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per basis: monthly log inputs from which every target is rebuilt (also in bootstrap)."""
    bill = np.log1p(rates["tb3ms"].shift(1) / 12)
    return {
        "crsp_usd": pd.DataFrame({
            "excess": np.log1p(returns["market"]) - bill,
            "total": np.log1p(returns["market"]),
            "nasdaq_rel": np.log1p(returns["nasdaq"]) - np.log1p(returns["top500"]),
        }),
        "etf_usd": pd.DataFrame({
            "excess": np.log1p(etf["spy_usd"]) - np.log1p(etf["cash_usd"]),
            "total": np.log1p(etf["spy_usd"]),
            "nasdaq_rel": np.log1p(etf["qqq_usd"]) - np.log1p(etf["spy_usd"]),
        }),
        "etf_krw": pd.DataFrame({
            "excess": np.log1p(etf["spy_krw"]) - np.log1p(etf["cash_usd"]),
            "total": np.log1p(etf["spy_krw"]),
            "nasdaq_rel": np.log1p(etf["qqq_krw"]) - np.log1p(etf["spy_krw"]),
        }),
    }


def input_column(test: Test) -> str:
    return {"excess_return": "excess", "drawdown": "total", "nasdaq_rel_return": "nasdaq_rel"}[test.target]


def target_fn(test: Test) -> Callable[[pd.Series], pd.Series]:
    if test.target == "drawdown":
        return lambda s: forward_max_drawdown(s.transform(np.expm1), DRAWDOWN_H)
    return lambda s: forward_log_sum(s, test.horizon)


def window(s: pd.Series, bounds: tuple[pd.Period, pd.Period]) -> pd.Series:
    return s.loc[(s.index >= bounds[0]) & (s.index <= bounds[1])]


def bootstrap_job(job: tuple[Test, np.ndarray, np.ndarray, float, int]) -> tuple[Test, float]:
    test, monthly, x, t_obs, seed = job
    return test, bootstrap_null_p(monthly, x, target_fn(test), test.horizon - 1, t_obs, DRAWS, seed)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rates = monthly_rates()
    returns = crsp_monthly_returns()
    x_all, nasdaq_coverage = predictors(rates)
    inputs = log_inputs(returns, rates, etf_monthly())
    x_all["P4_nasdaq_rel_ep"] = x_all["P4_nasdaq_rel_ep"].where(nasdaq_coverage >= NASDAQ_MIN_COVERAGE)

    tests = [Test(p, "excess_return", h) for p in ("P1_log_cape", "P2_top500_ep", "P3_erp") for h in HORIZONS]
    tests += [Test(p, "drawdown", DRAWDOWN_H) for p in ("P1_log_cape", "P2_top500_ep", "P3_erp")]
    tests += [Test("P4_nasdaq_rel_ep", "nasdaq_rel_return", h) for h in HORIZONS]

    rows, jobs = [], []
    for k, test in enumerate(tests):
        fn = target_fn(test)
        x = x_all[test.predictor]
        monthly = inputs["crsp_usd"][input_column(test)]
        xd, md = window(x, DISCOVERY), window(monthly, DISCOVERY)
        valid = (xd.notna() & md.notna()).to_numpy()
        # The last contiguous run of valid months: persistent-predictor bootstrap needs no gaps.
        breaks = np.flatnonzero(~valid)
        first = 0 if len(breaks) == 0 else int(breaks[-1]) + 1
        xd, md = xd.iloc[first:], md.iloc[first:]
        row: dict[str, object] = {"predictor": test.predictor, "target": test.target,
                                  "horizon_m": test.horizon, "disc_first": str(xd.index[0]) if len(xd) else "",
                                  "disc_months": len(xd)}
        if len(xd) < MIN_DISCOVERY_MONTHS:
            row["status"] = f"excluded: {len(xd)} contiguous discovery months < {MIN_DISCOVERY_MONTHS}"
            rows.append(row)
            continue
        yd = fn(md)
        fit = ols_newey_west(yd.to_numpy(), xd.to_numpy(), test.horizon - 1)
        row.update({"status": "tested", "disc_n": fit.n, "disc_beta": fit.beta, "disc_t_nw": fit.t_nw,
                    "disc_r2": fit.r2, "sign_ok": bool(np.sign(fit.beta) == EXPECTED_SIGN[test.predictor])})
        for basis, table in inputs.items():
            series = table[input_column(test)]
            if basis != "crsp_usd":
                series = pd.concat([monthly.loc[monthly.index < VALIDATION[0]], window(series, VALIDATION)])
            y = fn(series)
            r2, n = oos_r2(window(y, (DISCOVERY[0], VALIDATION[1])), x.reindex(y.index), test.horizon, VALIDATION[0])
            yv = window(y, VALIDATION)
            vfit = ols_newey_west(yv.to_numpy(), x.reindex(yv.index).to_numpy(), test.horizon - 1)
            row.update({f"val_{basis}_oos_r2": r2, f"val_{basis}_n": n,
                        f"val_{basis}_beta": vfit.beta, f"val_{basis}_t_nw": vfit.t_nw})
        rows.append(row)
        jobs.append((test, md.to_numpy(), xd.to_numpy(), fit.t_nw, 1000 + k))

    # Two workers keep the shared 4-core host below the user's 95% CPU cap.
    with ProcessPoolExecutor(max_workers=2) as pool:
        boot = dict(pool.map(bootstrap_job, jobs))
    table = pd.DataFrame(rows)
    tested = table["status"] == "tested"
    keys = [Test(str(p), str(t), int(h)) for p, t, h in zip(table["predictor"], table["target"], table["horizon_m"], strict=True)]
    table["disc_p_boot"] = [boot.get(key, np.nan) for key in keys]
    table.loc[tested, "disc_p_holm"] = holm(table.loc[tested, "disc_p_boot"]).to_numpy()
    table["pass_discovery"] = tested & table["sign_ok"].eq(True) & (table["disc_p_holm"] < ALPHA)
    same_sign = np.sign(table["val_etf_krw_beta"]) == np.sign(table["disc_beta"])
    table["pass_validation"] = tested & (table["val_etf_usd_oos_r2"] > 0) & (table["val_etf_krw_oos_r2"] > 0) & same_sign
    table["pass"] = table["pass_discovery"] & table["pass_validation"]
    table.to_csv(OUT / "stage1_predictability.csv", index=False, float_format="%.6f")

    # Aggregate CRSP returns stay local (licensed index-like product); publish predictors only.
    series = x_all.join(rates).join(nasdaq_coverage.rename("nasdaq_ep_coverage"))
    series = series.loc[(series.index >= pd.Period("1962-01", "M")) & (series.index <= VALIDATION[1])]
    series.index = pd.PeriodIndex(series.index).to_timestamp(how="end").normalize()
    series.index.name = "month_end"
    series.round(6).to_csv(OUT / "stage1_monthly_series.csv")
    show = ["predictor", "target", "horizon_m", "disc_months", "disc_beta", "disc_t_nw", "disc_p_boot",
            "disc_p_holm", "val_etf_usd_oos_r2", "val_etf_krw_oos_r2", "val_crsp_usd_oos_r2", "pass", "status"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table[show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
