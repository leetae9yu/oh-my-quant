"""Validate closed-form BIL, TLT and QLD models against actual CRSP ETFs.

Usage: uv run python -m scripts.check_structural_models OUT_DIR
Writes validation.csv (daily and monthly fit statistics), qld_spread.csv
(financing spread by subperiod) and qld_proxy_2000.csv (aggregate annual
proxy vs QQQ returns). Needs local data/raw files; nothing licensed is written
beyond annual aggregates.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from omq.models.structural import (
    bill_return, bond_fund_return, fit_growth_spread, leveraged_return,
)

ROOT = Path(__file__).resolve().parents[1]
PERMNOS = {"SPY": 84398, "QQQ": 86755, "BIL": 92027, "TLT": 89468}
FEES = {"BIL": 0.00135, "TLT": 0.0015, "QLD": 0.0095}
TLT_MATURITIES = (20.0, 22.5, 25.0, 27.5, 30.0)
QLD_START = pd.Timestamp("2006-06-22")


def load() -> tuple[pd.DatetimeIndex, dict[str, np.ndarray], np.ndarray]:
    etf = pd.read_parquet(ROOT / "data/raw/crsp_etf_daily.parquet")
    qld = pd.read_parquet(ROOT / "data/raw/crsp_qld_daily.parquet")
    yields = pd.read_parquet(ROOT / "data/raw/treasury_yields.parquet")
    days = pd.DatetimeIndex(sorted(etf.loc[etf["permno"] == PERMNOS["SPY"], "date"].unique()))
    series: dict[str, np.ndarray] = {
        ticker: etf.loc[etf["permno"] == permno].set_index("date")["ret"]
        .reindex(days).to_numpy(dtype=float)
        for ticker, permno in PERMNOS.items()
    }
    series["QLD"] = qld.set_index("date")["ret"].reindex(days).to_numpy(dtype=float)
    for column, key in (("3 Mo", "y3m"), ("20 Yr", "y20")):
        dated = pd.Series(
            yields[column].to_numpy(dtype=float), index=pd.DatetimeIndex(yields["date"]),
        ).dropna() / 100
        series[key] = dated.reindex(dated.index.union(days)).ffill().reindex(days).to_numpy()
    gaps = np.diff(days.to_numpy()).astype("timedelta64[D]").astype(float)
    return days, series, np.r_[np.nan, gaps / 365.0]


def fit(days: pd.DatetimeIndex, model: np.ndarray, actual: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    keep = mask & np.isfinite(model) & np.isfinite(actual)
    frame = pd.DataFrame({"m": model[keep], "a": actual[keep]}, index=days[keep])
    monthly = (1 + frame).groupby(pd.DatetimeIndex(frame.index).to_period("M")).prod() - 1
    years = len(frame) / 252
    growth = np.log1p(frame).sum()
    return {
        "days": float(len(frame)),
        "model_cagr": float(np.expm1(growth["m"] / years)),
        "actual_cagr": float(np.expm1(growth["a"] / years)),
        "daily_corr": float(np.corrcoef(frame["m"], frame["a"])[0, 1]),
        "monthly_corr": float(np.corrcoef(monthly["m"], monthly["a"])[0, 1]),
        "monthly_te": float((monthly["m"] - monthly["a"]).std() * np.sqrt(12)),
        "model_vol": float(monthly["m"].std() * np.sqrt(12)),
        "actual_vol": float(monthly["a"].std() * np.sqrt(12)),
    }


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    days, s, dt = load()
    rows: list[dict[str, str | float]] = []
    bil_mask = days >= pd.Timestamp("2007-07-01")
    rows.append({"asset": "BIL", "variant": "3m_accrual"} | fit(
        days, bill_return(s["y3m"], dt, FEES["BIL"]), s["BIL"], bil_mask,
    ))
    tlt_mask = days >= pd.Timestamp("2002-08-01")
    for maturity in TLT_MATURITIES:
        model = bond_fund_return(s["y20"], dt, FEES["TLT"], maturity)
        rows.append({"asset": "TLT", "variant": f"20y_yield_maturity_{maturity}"} | fit(
            days, model, s["TLT"], tlt_mask,
        ))

    qld_mask = days >= QLD_START
    actual = np.where(qld_mask, s["QLD"], np.nan)
    spread = fit_growth_spread(actual, s["QQQ"], s["y3m"], dt, 2.0, FEES["QLD"])
    for name, value in (("zero_spread", 0.0), ("fitted_spread", spread)):
        model = leveraged_return(s["QQQ"], s["y3m"], dt, 2.0, FEES["QLD"], value)
        rows.append({"asset": "QLD", "variant": name} | fit(days, model, s["QLD"], qld_mask))
    naive = np.r_[np.nan, 2 * s["QQQ"][1:] - FEES["QLD"] / 252]
    rows.append({"asset": "QLD", "variant": "naive_2x_minus_fee"} | fit(days, naive, s["QLD"], qld_mask))

    with (out / "validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (out / "qld_spread.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("first", "last", "fitted_spread", "mean_3m_yield"))
        for first, last in (
            ("2006-06-22", "2025-12-31"), ("2006-06-22", "2012-12-31"),
            ("2013-01-01", "2019-12-31"), ("2020-01-01", "2025-12-31"),
        ):
            window = (days >= pd.Timestamp(first)) & (days <= pd.Timestamp(last))
            value = fit_growth_spread(
                np.where(window, s["QLD"], np.nan), s["QQQ"], s["y3m"], dt, 2.0, FEES["QLD"],
            )
            writer.writerow((first, last, f"{value:.6f}", f"{np.nanmean(s['y3m'][window]):.6f}"))

    proxy = leveraged_return(s["QQQ"], s["y3m"], dt, 2.0, FEES["QLD"], spread)
    frame = pd.DataFrame({"QLD_proxy": proxy, "QQQ": s["QQQ"], "QLD_actual": s["QLD"]}, index=days)
    listed = frame.loc[frame.index >= pd.Timestamp("1999-04-02")]
    annual = (1 + listed).groupby(pd.DatetimeIndex(listed.index).year).prod() - 1
    annual.loc[annual.index <= 2006, "QLD_actual"] = np.nan
    annual.round(6).to_csv(out / "qld_proxy_2000.csv", index_label="year")
    print(f"fitted QLD spread {spread:.6f}", file=sys.stderr)


if __name__ == "__main__":
    main()
