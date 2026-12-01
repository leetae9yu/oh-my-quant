"""Backtest pre-registered fixed-weight KRW monthly DCA portfolios.

Usage: uv run python scripts/run_portfolio_backtests.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioPlan, Rebalance, make_market, run_portfolio_dca

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "portfolio"
MONTHLY_KRW = 500_000
LAST_MONTH = pd.Timestamp("2025-12-01")
PERMNOS = {"SPY": 84398, "QQQ": 86755, "TLT": 89468, "GLD": 90448, "BIL": 92027}
PORTFOLIOS: dict[str, dict[str, float]] = {
    "SPY100": {"SPY": 1.0},
    "QQQ100": {"QQQ": 1.0},
    "SPY50_QQQ50": {"SPY": .5, "QQQ": .5},
    "SPY60_TLT40": {"SPY": .6, "TLT": .4},
    "QQQ60_TLT40": {"QQQ": .6, "TLT": .4},
    "SPY40_QQQ40_GLD20": {"SPY": .4, "QQQ": .4, "GLD": .2},
    "SPY40_QQQ40_BIL20": {"SPY": .4, "QQQ": .4, "BIL": .2},
    "SPY35_QQQ35_TLT15_GLD15": {"SPY": .35, "QQQ": .35, "TLT": .15, "GLD": .15},
    "SPY30_QQQ30_TLT20_GLD20": {"SPY": .3, "QQQ": .3, "TLT": .2, "GLD": .2},
    "SPY20_QQQ50_TLT15_GLD15": {"SPY": .2, "QQQ": .5, "TLT": .15, "GLD": .15},
    "SPY30_TLT40_GLD15_BIL15": {"SPY": .3, "TLT": .4, "GLD": .15, "BIL": .15},
    "SPY25_TLT25_GLD25_BIL25": {"SPY": .25, "TLT": .25, "GLD": .25, "BIL": .25},
}
MODES: tuple[Rebalance, ...] = ("buy_underweight", "pro_rata")
BASES = {
    "after_tax_real_etf": "2007-06-01",
    "pre_tax_with_proxies": "1999-05-01",
}

raw = pd.read_parquet(ROOT / "data/raw/crsp_etf_daily.parquet")
distributions = pd.read_parquet(ROOT / "data/raw/crsp_etf_distributions.parquet")
raw_fx = pd.read_parquet(ROOT / "data/raw/fx_gbp_daily.parquet")
panel = pd.read_parquet(ROOT / "data/processed/returns_usd.parquet")
actual = raw_fx.loc[raw_fx["exrattpd"] == "AR"].pivot(index="date", columns="tocurd", values="exratd")
usdkrw = actual["KRW"].div(actual["USD"])
usdkrw.index = kst_closes(pd.DatetimeIndex(usdkrw.index))
usdkrw = usdkrw.reindex(usdkrw.index.union(panel.index)).sort_index().ffill()


def etf_frame(column: str) -> pd.DataFrame:
    frame = {}
    for ticker, permno in PERMNOS.items():
        series = raw.loc[raw["permno"] == permno].set_index("date")[column]
        series.index = kst_closes(pd.DatetimeIndex(series.index))
        frame[ticker] = series.reindex(panel.index)
    return pd.DataFrame(frame)


proxied = panel.rename(columns={"SPX": "SPY", "NDX": "QQQ", "LTT": "TLT", "GOLD": "GLD", "CASH": "BIL"})
MARKETS = {
    "after_tax_real_etf": make_market(
        etf_frame("retx"), etf_frame("ret"), usdkrw,
        {t: distributions.loc[distributions["permno"] == p, ["ex_date", "pay_date"]]
         for t, p in PERMNOS.items()},
    ),
    "pre_tax_with_proxies": make_market(proxied[list(PERMNOS)], proxied[list(PERMNOS)], usdkrw, {}),
}


Job = tuple[str, str, str, str, Rebalance, str, str]


def _run(job: Job) -> dict[str, object]:
    basis, window, horizon_label, portfolio, mode, first, last = job
    taxed = basis == "after_tax_real_etf"
    plan = PortfolioPlan(
        PORTFOLIOS[portfolio], first, last, monthly_krw=MONTHLY_KRW, rebalance=mode,
        us_dividend_withholding=.15 if taxed else 0.0,
        capital_gains_rate=.22 if taxed else 0.0, korean_dividend_tax=taxed,
    )
    result = run_portfolio_dca(MARKETS[basis], plan)
    return {
        "basis": basis, "window": window, "horizon": horizon_label, "mode": mode,
        "portfolio": portfolio, "first_month": first[:7], "last_month": last[:7],
        "paid_krw": result.paid_krw, "terminal_krw": result.terminal_krw,
        "multiple": result.terminal_krw / result.paid_krw, "xirr": result.xirr,
        "twr_cagr": result.twr_cagr, "vol": result.vol, "mdd": result.mdd,
        "cvar95": result.cvar95, "capital_gains_tax_krw": result.capital_gains_tax_krw,
        "us_withheld_krw": result.us_withheld_krw,
        "korean_dividend_tax_krw": result.korean_dividend_tax_krw,
        "max_annual_dividends_krw": result.max_annual_dividends_krw,
        **{f"final_w_{t}": w for t, w in result.final_weights.items()},
    }


def _jobs() -> list[Job]:
    jobs: list[Job] = []
    for basis, start in BASES.items():
        windows = [("full", "full", start, LAST_MONTH)]
        for years in (10, 15):
            last_start = LAST_MONTH - pd.DateOffset(months=12 * years - 1)
            for first in pd.date_range(start, last_start, freq="MS"):
                windows.append((f"{first:%Y-%m}", f"{years}y", str(first.date()),
                                first + pd.DateOffset(months=12 * years - 1)))
        for window, horizon, first, last in windows:
            for portfolio in PORTFOLIOS:
                for mode in MODES:
                    jobs.append((basis, window, horizon, portfolio, mode,
                                 str(pd.Timestamp(first).date()), str(pd.Timestamp(last).date())))
    return jobs


def _judge(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["basis", "window", "horizon"]
    spy = table.loc[table.portfolio == "SPY100"].drop_duplicates(keys).set_index(keys)
    qqq = table.loc[table.portfolio == "QQQ100"].drop_duplicates(keys).set_index(keys)
    indexed = table.set_index(keys)
    out = table.copy()
    out["spy_xirr"] = spy["xirr"].reindex(indexed.index).to_numpy()
    for metric in ("vol", "mdd", "cvar95"):
        out[f"qqq_{metric}"] = qqq[metric].reindex(indexed.index).to_numpy()
    out["beats_spy_return"] = out.xirr > out.spy_xirr
    out["below_qqq_risk"] = (out.vol < out.qqq_vol) & (out.mdd > out.qqq_mdd) & (out.cvar95 > out.qqq_cvar95)
    out["passes"] = out.beats_spy_return & out.below_qqq_risk
    out["xirr_minus_spy"] = out.xirr - out.spy_xirr
    return out


def _charts(full: pd.DataFrame, summary: pd.DataFrame) -> None:
    main = full[(full.basis == "after_tax_real_etf") & (full["mode"] == "buy_underweight")]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter(-main.mdd * 100, main.xirr * 100, c=["tab:red" if p in ("SPY100", "QQQ100") else "tab:blue" for p in main.portfolio])
    for _, row in main.iterrows():
        ax.annotate(str(row.portfolio), (-row.mdd * 100, row.xirr * 100), fontsize=7, xytext=(4, 2), textcoords="offset points")
    spy_xirr = float(main.loc[main.portfolio == "SPY100", "xirr"].iloc[0])
    qqq_mdd = float(main.loc[main.portfolio == "QQQ100", "mdd"].iloc[0])
    ax.axhline(spy_xirr * 100, ls="--", c="gray", lw=.8, label="SPY after-tax XIRR (return floor)")
    ax.axvline(-qqq_mdd * 100, ls=":", c="gray", lw=.8, label="QQQ KRW TWR max drawdown (risk ceiling)")
    ax.set_xlabel("Max drawdown of KRW time-weighted return (%)")
    ax.set_ylabel("After-tax XIRR (%)")
    ax.set_title("Fixed weights, 500k KRW/month, 2007-06..2025-12, buy-underweight, after tax")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fixed_weight_risk_return_2007.png", dpi=150)
    plt.close(fig)

    rolling = summary[(summary["mode"] == "buy_underweight") & (summary.horizon != "full")]
    pivot = rolling.pivot_table(index="portfolio", columns=["basis", "horizon"], values="pass_rate")
    pivot = pivot.drop(index=["SPY100", "QQQ100"]).sort_values(("after_tax_real_etf", "10y"))
    ax = (pivot * 100).plot.barh(figsize=(10, 7))
    ax.set_xlabel("Share of rolling windows passing both targets (%)")
    ax.set_title("Beat SPY after-tax XIRR AND lower vol/MDD/CVaR than QQQ (buy-underweight)")
    ax.legend(fontsize=8, title="")
    plt.tight_layout()
    plt.savefig(OUT / "fixed_weight_rolling_pass_rates.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        table = pd.DataFrame(list(pool.map(_run, _jobs(), chunksize=32)))
    judged = _judge(table)
    full = judged[judged.window == "full"]
    rolling = judged[judged.window != "full"]
    summary = judged.groupby(["basis", "horizon", "mode", "portfolio"]).agg(
        windows=("window", "size"), pass_rate=("passes", "mean"),
        beats_spy_rate=("beats_spy_return", "mean"), below_qqq_risk_rate=("below_qqq_risk", "mean"),
        median_xirr_minus_spy=("xirr_minus_spy", "median"), median_xirr=("xirr", "median"),
        median_mdd=("mdd", "median"), worst_mdd=("mdd", "min"), median_vol=("vol", "median"),
        median_multiple=("multiple", "median"), max_annual_dividends_krw=("max_annual_dividends_krw", "max"),
        korean_dividend_tax_krw=("korean_dividend_tax_krw", "max"),
    ).reset_index()
    full.to_csv(OUT / "fixed_weight_full_period.csv", index=False, encoding="utf-8-sig")
    rolling.to_csv(OUT / "fixed_weight_rolling_windows.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "fixed_weight_rolling_summary.csv", index=False, encoding="utf-8-sig")
    _charts(full, summary)
    cols = ["basis", "mode", "portfolio", "terminal_krw", "xirr", "vol", "mdd", "cvar95", "passes"]
    print(full[cols].to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(summary[summary.horizon != "full"].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("jobs", len(table), "max annual dividends", float(np.nanmax(table.max_annual_dividends_krw)))
