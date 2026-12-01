"""Preregistered H3 monthly variance-scaling exposure rules."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, pow
from typing import Final, Literal, override

import numpy as np
import pandas as pd  # noqa: PANDAS_OK

from omq.data.panel import kst_closes

type Policy = Literal["V0", "V1", "V2"]
type ScalingPolicy = Literal["V1", "V2"]
type Weights = dict[str, float]

TARGET_EXPOSURE: Final = 0.8
PRE_QLD_CAP: Final = 1.0
POST_QLD_CAP: Final = 1.5
QLD_FIRST_MONTH: Final = pd.Period("2006-07", freq="M")


@dataclass(frozen=True, slots=True)
class VarianceScalingError(Exception):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class Calibration:
    policy: ScalingPolicy
    exponent: float
    cap: float
    constant: float
    target_mean: float
    achieved_mean: float
    mean_error: float
    minimum_exposure: float
    maximum_exposure: float


@dataclass(frozen=True, slots=True)
class VarianceSignal:
    month: pd.Period
    funding_at_kst: pd.Timestamp
    sample_month: pd.Period
    variance: float
    observations: int
    last_signal_close_kst: pd.Timestamp


@dataclass(frozen=True, slots=True)
class Coefficients:
    v1_l1: Calibration
    v1_l15: Calibration
    v2_l1: Calibration
    v2_l15: Calibration

    def select(self, policy: ScalingPolicy, cap: float) -> Calibration:
        """Return the frozen calibration for one policy and listing cap."""
        choices = {
            ("V1", PRE_QLD_CAP): self.v1_l1,
            ("V1", POST_QLD_CAP): self.v1_l15,
            ("V2", PRE_QLD_CAP): self.v2_l1,
            ("V2", POST_QLD_CAP): self.v2_l15,
        }
        key = (policy, cap)
        if key not in choices:
            raise VarianceScalingError(
                f"unsupported policy/cap calibration: {policy}/{cap}"
            )
        return choices[key]


def prior_us_month_variance(
    returns: pd.Series,
    funding: pd.Timestamp,
) -> tuple[pd.Period, float, int, pd.Timestamp]:
    """Use only the completed prior US calendar month's daily observations."""
    closes = pd.DatetimeIndex(returns.index)
    if closes.tz is None or funding.tzinfo is None:
        raise VarianceScalingError("returns and funding must be timezone-aware")
    decision_month = funding.tz_convert("Asia/Seoul").tz_localize(None).to_period("M")
    sample_month = decision_month - 1
    us_months = closes.tz_convert("America/New_York").tz_localize(None).to_period("M")
    eligible = (us_months == sample_month) & (closes < funding)
    sample = returns.loc[eligible].to_numpy(dtype=float)
    if len(sample) < 2 or not np.isfinite(sample).all():
        raise VarianceScalingError(
            f"{sample_month} requires at least two finite prior-month returns"
        )
    variance = float(np.var(sample, ddof=1))
    if not np.isfinite(variance) or variance <= 0:
        raise VarianceScalingError(
            f"{sample_month} variance must be finite and positive"
        )
    return sample_month, variance, len(sample), closes[eligible][-1]


def nasdaq_proxy_returns(inputs: pd.DataFrame) -> pd.Series:
    """Recover the existing CRSP Nasdaq learning proxy as daily total returns."""
    days = pd.DatetimeIndex(inputs.index)
    return pd.Series(
        np.expm1(inputs["nasdaq"].to_numpy(dtype=float)),
        index=kst_closes(days),
        name="QQQ",
    )


def monthly_variances(
    returns: pd.Series,
    funding_times: Sequence[pd.Timestamp],
) -> tuple[VarianceSignal, ...]:
    """Build one causal variance signal for each monthly funding decision."""
    signals: list[VarianceSignal] = []
    for funding in funding_times:
        sample_month, variance, observations, last_close = prior_us_month_variance(
            returns, funding
        )
        decision_month = funding.tz_convert("Asia/Seoul").tz_localize(None).to_period("M")
        signals.append(VarianceSignal(
            month=decision_month,
            funding_at_kst=funding,
            sample_month=sample_month,
            variance=variance,
            observations=observations,
            last_signal_close_kst=last_close,
        ))
    return tuple(signals)


def _scaled_exposures(
    variances: Sequence[float],
    constant: float,
    exponent: float,
    cap: float,
) -> tuple[float, ...]:
    return tuple(
        min(cap, constant / pow(variance, exponent))
        for variance in variances
    )


def calibrate(
    variances: Sequence[float],
    policy: ScalingPolicy,
    cap: float,
) -> Calibration:
    """Solve once for a clipped training mean equal to the fixed 0.8 target."""
    values = tuple(variances)
    if (
        len(values) == 0
        or not all(isfinite(value) for value in values)
        or any(value <= 0 for value in values)
    ):
        raise VarianceScalingError("calibration variances must be finite and positive")
    if cap < TARGET_EXPOSURE:
        raise VarianceScalingError("exposure cap cannot be below the target mean")
    exponent = {"V1": 0.5, "V2": 1.0}[policy]
    low = 0.0
    high = cap * max(pow(value, exponent) for value in values)
    for _ in range(100):
        midpoint = (low + high) / 2
        if (
            sum(_scaled_exposures(values, midpoint, exponent, cap)) / len(values)
            < TARGET_EXPOSURE
        ):
            low = midpoint
        else:
            high = midpoint
    constant = (low + high) / 2
    exposures = _scaled_exposures(values, constant, exponent, cap)
    achieved = sum(exposures) / len(exposures)
    return Calibration(
        policy=policy,
        exponent=exponent,
        cap=cap,
        constant=constant,
        target_mean=TARGET_EXPOSURE,
        achieved_mean=achieved,
        mean_error=achieved - TARGET_EXPOSURE,
        minimum_exposure=min(exposures),
        maximum_exposure=max(exposures),
    )


def calibrate_coefficients(
    variances: Sequence[float],
) -> Coefficients:
    """Freeze all four H3 coefficients from the same pre-evaluation signals."""
    return Coefficients(
        v1_l1=calibrate(variances, "V1", PRE_QLD_CAP),
        v1_l15=calibrate(variances, "V1", POST_QLD_CAP),
        v2_l1=calibrate(variances, "V2", PRE_QLD_CAP),
        v2_l15=calibrate(variances, "V2", POST_QLD_CAP),
    )


def exposure(
    policy: Policy,
    variance: float,
    month: pd.Period,
    coefficients: Coefficients,
) -> float:
    """Map one observed variance to the preregistered clipped exposure."""
    if not np.isfinite(variance) or variance <= 0:
        raise VarianceScalingError("signal variance must be finite and positive")
    cap = POST_QLD_CAP if month >= QLD_FIRST_MONTH else PRE_QLD_CAP
    calibrations: dict[Policy, Calibration | None] = {
        "V0": None,
        "V1": coefficients.select("V1", cap),
        "V2": coefficients.select("V2", cap),
    }
    calibration = calibrations[policy]
    if calibration is None:
        return TARGET_EXPOSURE
    raw_exposure = calibration.constant / pow(
        variance, calibration.exponent
    )
    return cap if raw_exposure > cap else raw_exposure


def weights_for_exposure(value: float, qld_eligible: bool) -> Weights:
    """Translate equity exposure to QQQ/BIL or QQQ/QLD without GLD."""
    cap = POST_QLD_CAP if qld_eligible else PRE_QLD_CAP
    if not np.isfinite(value) or value < 0 or value > cap:
        raise VarianceScalingError(
            f"exposure must be finite and within [0, {cap}]"
        )
    if value <= 1:
        weights = {"QQQ": value, "BIL": 1 - value}
    else:
        weights = {"QLD": value - 1, "QQQ": 2 - value}
    return {ticker: float(weight) for ticker, weight in weights.items() if weight > 0}
