"""C/D forecasts, ordered SPY/QQQ/GLD/BIL/KRW cash/USD cash."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omq.research.currency_risk import compustat_usdkrw, preceding_fx
from omq.research.risk_program_inputs import ASSETS
from omq.strategies.cash_risk_optimization import cash_es_target, desired_cash_target

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CashForecast:
    month: str
    funding: pd.Timestamp
    mean: Array
    covariance: Array
    volatility_cap: float
    desired: Array
    joint: Array
    independent: Array


@dataclass(frozen=True, slots=True)
class FxRule:
    threshold: float
    constant_fraction: float
    variances: dict[str, float]
    source_dates: dict[str, str]
    warmup_provenance: str = "No additional warmup source"


def fx_conversion_rule(
    raw: pd.DataFrame, funding: pd.DatetimeIndex, legacy_warmup: pd.DataFrame | None = None,
) -> FxRule:
    """Calibrate on monthly 1985-1999 decisions, using 63 dated FX returns."""
    quotes = compustat_usdkrw(raw)
    provenance = "Compustat AR quotes only"
    if legacy_warmup is not None:
        # The early licensed observations exist, but their rate-type field is
        # unclassified. Keep that provenance explicit; never relabel them AR.
        if not legacy_warmup.exrattpd.isna().all() or legacy_warmup.date.max() >= quotes.index.min():
            raise ValueError("Legacy warmup must be unclassified and precede all AR observations")
        early = legacy_warmup.pivot(index="date", columns="tocurd", values="exratd")
        pair = early[["KRW", "USD"]].dropna()
        if pair.empty or not np.isfinite(pair.to_numpy(dtype=float)).all() or (pair <= 0).any().any():
            raise ValueError("Legacy warmup requires positive, paired GBP-based currency quotes")
        quotes = pd.concat([pair.KRW / pair.USD, quotes]).sort_index()
        provenance = (
            "1984-01-02..1985-12-30 Compustat GBP cross quotes with NULL rate-type; "
            "1985-12-31 onward AR. Early rate-type equivalence is not independently verified."
        )
    quote_index = pd.DatetimeIndex(quotes.index).tz_localize(None)
    log_quotes = pd.Series(np.log(quotes.to_numpy(dtype=float)), index=quotes.index)
    variances = log_quotes.diff().rolling(63, min_periods=63).var(ddof=1)
    alignment = preceding_fx(quotes, funding)
    values: dict[str, float] = {}
    dates: dict[str, str] = {}
    training: list[float] = []
    for at, source in zip(funding, alignment.source_dates, strict=True):
        month = str(at.tz_localize(None).to_period("M"))
        if pd.isna(source):
            continue
        index = int(quote_index.get_indexer(pd.DatetimeIndex([source])).item())
        value = float(variances.iloc[index])
        if not np.isfinite(value):
            continue
        values[month], dates[month] = value, str(source.date())
        if "1985-01" <= month <= "1999-12":
            training.append(value)
    if len(training) != 180:
        raise ValueError(f"C2 requires 180 training decisions; got {len(training)}")
    threshold = float(np.median(training))
    constant = float(np.where(np.asarray(training) > threshold, 0.5, 1.0).mean())
    return FxRule(threshold, constant, values, dates, provenance)


def joint_currency_scenarios(usd: Array, fx: Array, month: str) -> tuple[Array, Array]:
    """Permute only FX observations; retain exactly the same USD/FX marginals."""
    seed = int.from_bytes(sha256(f"C3|{month}|20261004".encode()).digest()[:8], "little")
    shuffled = np.random.default_rng(seed).permutation(fx)
    return (1 + usd) * (1 + fx[:, None]) - 1, (1 + usd) * (1 + shuffled[:, None]) - 1


def prepare_cash_forecasts(path: Path) -> dict[str, CashForecast]:
    forecasts: dict[str, CashForecast] = {}
    with np.load(path, allow_pickle=False) as cache:
        if tuple(cache["assets"]) != ASSETS:
            raise ValueError("C/D input asset order does not match its frozen contract")
        for i, month in enumerate(cache["decision_month"].tolist()):
            funding = pd.Timestamp(int(cache["funding_ns"][i]), tz="UTC").tz_convert("Asia/Seoul")
            if not (cache["historical_label_end_ns"][i] < funding.value).all():
                raise ValueError(f"{month}: immature C/D labels")
            usd, fx = cache["historical_usd120x4"][i], cache["historical_fx120"][i]
            joint, independent = joint_currency_scenarios(usd, fx, month)
            extended = np.c_[joint, np.zeros(len(fx)), fx]
            sample = np.cov(extended, rowvar=False, ddof=1)
            covariance = 0.5 * (sample + np.diag(np.diag(sample)))
            if not np.allclose(covariance[:4, :4], cache["cov_krw"][i], atol=1e-12):
                raise ValueError(f"{month}: C/D common covariance differs from A/B cache")
            mean = np.r_[cache["mean_krw"][i], 0.0, float(fx.mean())]
            volatility_cap, es_cap = cache["spy_risk_caps"][i, 2:]
            scenarios = (np.c_[joint, np.zeros(len(fx))], np.c_[independent, np.zeros(len(fx))])
            forecasts[month] = CashForecast(
                month, funding, mean, covariance, float(volatility_cap),
                desired_cash_target(mean, covariance, float(volatility_cap)),
                cash_es_target(mean[:5], scenarios[0], float(es_cap)),
                cash_es_target(mean[:5], scenarios[1], float(es_cap)),
            )
    return forecasts
