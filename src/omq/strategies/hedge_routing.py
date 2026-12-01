"""Monthly target schedules that never sell the QQQ core.

Every signal uses only the last US close completed before the KST funding
time (09:00 on the first weekday), matching `run_portfolio_dca` order timing.
Thresholds are fixed before testing; results are retrospective diagnostics.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd

Weights = dict[str, float]


def fundings(first_month: str, last_month: str) -> list[pd.Timestamp]:
    return [
        (day + pd.offsets.BDay(0)).tz_localize("Asia/Seoul") + pd.Timedelta(hours=9)
        for day in pd.date_range(first_month, last_month, freq="MS")
    ]


def _signal_index(closes: pd.DatetimeIndex, funding: pd.Timestamp) -> int:
    """Last close strictly before funding (the engine buys at the next close)."""
    return int(closes.searchsorted(funding, side="right")) - 1


def _growth(returns: np.ndarray, end: int, sessions: int) -> float | None:
    window = returns[end - sessions + 1:end + 1]
    if end - sessions + 1 < 0 or not np.isfinite(window).all():
        return None
    return float(np.prod(1 + window))


def core_with_hedge(core: float, hedge: Mapping[str, float]) -> Weights:
    return {"QQQ": core} | {
        ticker: (1 - core) * share for ticker, share in hedge.items()
    }


def rate_regime_schedule(
    closes: pd.DatetimeIndex, yields: pd.DataFrame, first: str, last: str,
    core: float = 0.8, change_pp: float = 0.5,
) -> dict[str, Weights]:
    """Route the hedge by the 2Y Treasury yield change over 250 observations.

    Tightening (>= +change_pp) buys BIL, easing (<= -change_pp) buys TLT,
    otherwise GLD. Yields are dated by US day and must precede the signal day.
    """
    rates = yields.set_index(pd.DatetimeIndex(yields["date"]))["2 Yr"].dropna()
    us_days = pd.DatetimeIndex(rates.index)
    schedule: dict[str, Weights] = {}
    for funding in fundings(first, last):
        signal_day = closes[_signal_index(closes, funding)].tz_convert(
            "America/New_York"
        ).tz_localize(None).normalize()
        now = int(us_days.searchsorted(signal_day, side="right")) - 1
        if now < 250 or (signal_day - us_days[now]).days > 7:
            raise ValueError(f"No recent 2Y yield history before {funding}")
        change = float(rates.iloc[now] - rates.iloc[now - 250])
        hedge = (
            {"BIL": 1.0} if change >= change_pp
            else {"TLT": 1.0} if change <= -change_pp
            else {"GLD": 1.0}
        )
        schedule[f"{funding:%Y-%m}"] = core_with_hedge(core, hedge)
    return schedule


def hedge_trend_schedule(
    total: pd.DataFrame, first: str, last: str, core: float = 0.8,
) -> dict[str, Weights]:
    """Buy the hedge (GLD or TLT) with a positive 200-session total return.

    If both qualify, pick the higher 126-session return; if neither, BIL.
    Before 200 observed sessions (the 2000 cohort start) the hedge is GLD.
    """
    closes = pd.DatetimeIndex(total.index)
    returns = {ticker: total[ticker].to_numpy(dtype=float) for ticker in ("GLD", "TLT")}
    schedule: dict[str, Weights] = {}
    for funding in fundings(first, last):
        end = _signal_index(closes, funding)
        ranked: list[tuple[float, str]] = []
        warm = True
        for ticker, series in returns.items():
            long_run = _growth(series, end, 200)
            recent = _growth(series, end, 126)
            if long_run is None or recent is None:
                warm = False
                break
            if long_run > 1:
                ranked.append((recent, ticker))
        hedge = (
            {"GLD": 1.0} if not warm
            else {max(ranked)[1]: 1.0} if ranked else {"BIL": 1.0}
        )
        schedule[f"{funding:%Y-%m}"] = core_with_hedge(core, hedge)
    return schedule


def glide_schedule(
    first: str, last: str, start_core: float = 0.4, years: float = 10.0,
    hedges: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Weights]:
    """Raise QQQ linearly with portfolio age; the rest is the month's hedge.

    The hedge defaults to GLD50/BIL50; `hedges` maps YYYY-MM to a sleeve.
    Early deposits are small, so defensive early years cost little XIRR.
    """
    schedule: dict[str, Weights] = {}
    for age, funding in enumerate(fundings(first, last)):
        key = f"{funding:%Y-%m}"
        core = min(1.0, start_core + (1 - start_core) * age / (12 * years))
        hedge = {"GLD": 0.5, "BIL": 0.5} if hedges is None else hedges[key]
        schedule[key] = {"QQQ": 1.0} if core >= 1 else core_with_hedge(core, hedge)
    return schedule


def dry_powder_schedule(
    total: pd.DataFrame, first: str, last: str,
    core: float = 0.7, trigger: float = -0.20, reset: float = -0.05,
) -> dict[str, Weights]:
    """Hold BIL as dry powder; target 100% QQQ while QQQ is in a deep drawdown.

    Drawdown is QQQ total return from its trailing 252-session peak. Once
    triggered, the full-QQQ target holds until drawdown recovers above `reset`.
    """
    closes = pd.DatetimeIndex(total.index)
    returns = total["QQQ"].to_numpy(dtype=float)
    schedule: dict[str, Weights] = {}
    deployed = False
    for funding in fundings(first, last):
        end = _signal_index(closes, funding)
        window = returns[max(0, end - 251):end + 1]
        if not np.isfinite(window).all():
            raise ValueError(f"Missing QQQ history before {funding}")
        wealth = np.cumprod(1 + window)
        drawdown = float(wealth[-1] / max(1.0, float(wealth.max())) - 1)
        deployed = drawdown <= trigger or (deployed and drawdown < reset)
        schedule[f"{funding:%Y-%m}"] = (
            {"QQQ": 1.0} if deployed else core_with_hedge(core, {"BIL": 1.0})
        )
    return schedule
