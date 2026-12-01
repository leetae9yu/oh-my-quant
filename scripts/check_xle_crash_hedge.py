"""Predeclared XLE crash diagnostic across three observed crisis windows.

Usage: uv run python -m scripts.check_xle_crash_hedge
Retrospective exploration, not independent validation. GLD and BIL before listing
are estimates; XLK and XLE are observed CRSP ETFs from the 2000 cohort.
"""

import math

import numpy as np
import pandas as pd

from omq.data import sources
from omq.data.panel import kst_closes
from omq.data.wrds_conn import connect
from scripts.run_taxed_dotcom_benchmarks import price, total

XLE_PERMNO = 86454
WINDOWS = (
    ("dotcom", "2000-01-01", "2002-12-31"),
    ("financial", "2007-10-01", "2009-03-31"),
    ("inflation", "2022-01-01", "2022-12-31"),
)


def validate_xle(daily: pd.DataFrame, payouts: pd.DataFrame) -> None:
    """Reject incomplete CRSP sessions, return fields, or ordinary pay dates."""
    days = pd.DatetimeIndex(daily["date"])
    closes = kst_closes(days)
    required = pd.DatetimeIndex(price.index)
    if (daily.empty or not days.is_monotonic_increasing or not days.is_unique
            or set(daily["permno"]) != {XLE_PERMNO}
            or set(daily["ticker"].dropna()) != {"XLE"}):
        raise ValueError("XLE CRSP identity or session ordering is inconsistent")
    missing = required.difference(closes)
    if len(missing) or closes[0] > required[0] or closes[-1] < required[-1]:
        raise ValueError(f"XLE missing {len(missing)} required sessions")
    if daily[["ret", "retx", "prc", "div"]].isna().any().any():
        raise ValueError("XLE CRSP daily return, price, or dividend is null")
    if (daily["prc"] <= 0).any() or (daily[["ret", "retx"]] <= -1).any().any():
        raise ValueError("XLE CRSP daily price or return is invalid")
    if (payouts["permno"] != XLE_PERMNO).any() or payouts[[
        "ex_date", "pay_date", "amount",
    ]].isna().any().any() or (payouts["amount"] <= 0).any():
        raise ValueError("XLE ordinary distribution identity or payment date is invalid")
    if (payouts["pay_date"] < payouts["ex_date"]).any():
        raise ValueError("XLE ordinary distribution payment precedes ex-date")
    ex_dates = pd.DatetimeIndex(payouts["ex_date"])
    if len(ex_dates.difference(days)):
        raise ValueError("XLE ordinary distribution ex-date lacks a session")
    ordinary = payouts.groupby("ex_date")["amount"].sum()
    listed = daily.set_index("date")
    observed = listed["div"]
    if not np.allclose(
        ordinary.reindex(days, fill_value=0).to_numpy(),
        observed.to_numpy(), rtol=1e-5, atol=1e-6,
    ):
        raise ValueError("XLE daily ordinary amounts disagree with dated payments")
    implied = listed["ret"] - listed["retx"]
    if (implied < -1e-9).any() or ((implied > 1e-9) != (observed > 0)).any():
        raise ValueError("XLE total/price returns disagree with ordinary distributions")


def hedge_scores(frame: pd.DataFrame) -> tuple[list[tuple[str, int, float, float, float, float, str]], bool]:
    """Bottom ceil(5%) XLK sessions per window, with paired USD total returns."""
    scores: list[tuple[str, int, float, float, float, float, str]] = []
    for name, start, end in WINDOWS:
        dates = pd.DatetimeIndex(frame.index).tz_convert("America/New_York").tz_localize(None)
        window = frame.loc[
            (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)),
            ["XLK", "XLE", "GLD", "BIL"],
        ]
        if window.empty or window.isna().any().any():
            raise ValueError(f"Incomplete return panel in {name} stress window")
        worst = window.nsmallest(math.ceil(len(window) * 0.05), "XLK")
        dates_used = ",".join(
            pd.DatetimeIndex(worst.index).tz_convert("America/New_York").strftime("%Y-%m-%d")
        )
        scores.append((
            name, len(worst), float(worst["XLK"].mean()),
            float(worst["XLE"].mean()), float(worst["GLD"].mean()),
            float(worst["BIL"].mean()), dates_used,
        ))
    passed = (
        all(row[3] >= 0 for row in scores)
        and sum(row[3] > row[4] for row in scores) >= 2
    )
    return scores, passed


def main() -> None:
    db = connect()
    try:
        daily = sources.crsp_daily(db, [XLE_PERMNO], "1999-04-01", "2025-12-31")
        payouts = sources.crsp_ordinary_distributions(
            db, [XLE_PERMNO], "1999-04-01", "2025-12-31",
        )
    finally:
        db.close()
    validate_xle(daily, payouts)
    print(
        f"XLE permno={XLE_PERMNO} observed_sessions={len(daily)} "
        + f"ordinary_payments={len(payouts)} "
        + f"first={daily['date'].iloc[0]:%Y-%m-%d} "
        + f"last={daily['date'].iloc[-1]:%Y-%m-%d}"
    )
    xle = daily.set_index(kst_closes(pd.DatetimeIndex(daily["date"]))).reindex(price.index)
    diagnostics = total[["GLD", "BIL"]].assign(XLE=xle["ret"])
    # XLK is loaded separately as an observed CRSP ETF, never as a proxy.
    db = connect()
    try:
        xlk = sources.crsp_daily(db, [86457], "1999-04-01", "2025-12-31")
    finally:
        db.close()
    xlk_rows = xlk.set_index(kst_closes(pd.DatetimeIndex(xlk["date"]))).reindex(price.index)
    if xlk_rows["ret"].isna().any():
        raise ValueError("XLK observed return panel is incomplete")
    diagnostics["XLK"] = xlk_rows["ret"]
    scores, passed = hedge_scores(diagnostics)
    for name, count, xlk_mean, xle_mean, gld_mean, bil_mean, dates_used in scores:
        window = next((start, end) for label, start, end in WINDOWS if label == name)
        us_days = pd.DatetimeIndex(diagnostics.index).tz_convert(
            "America/New_York"
        ).tz_localize(None)
        sample = diagnostics.loc[
            (us_days >= pd.Timestamp(window[0]))
            & (us_days <= pd.Timestamp(window[1]))
        ]
        worst = sample.nsmallest(count, "XLK")
        print(
            f"{name}: n={count}/{len(sample)} XLK={xlk_mean:+.6%} "
            + f"XLE={xle_mean:+.6%} GLD={gld_mean:+.6%} BIL={bil_mean:+.6%} "
            + f"XLE_co_crash={(worst['XLE'] < 0).mean():.2%} "
            + f"XLE_minus_GLD={xle_mean-gld_mean:+.6%} dates={dates_used}"
        )
    if not passed:
        print("REJECT XLE universal crash hedge; no trading strategy or rolling test run")
        return
    print("PASS hindsight diagnostic only; no costed strategy has been tested")


if __name__ == "__main__":
    main()
