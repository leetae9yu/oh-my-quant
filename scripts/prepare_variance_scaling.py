"""Prepare preregistered H3 monthly variance-scaling schedules.

Usage: uv run python -m scripts.prepare_variance_scaling
Writes ignored artifacts under data/processed/next_experiments/.
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd  # noqa: PANDAS_OK

from omq.research.conditional_inputs import LearningDaily, learning_daily
from omq.strategies.hedge_routing import fundings
from omq.strategies.variance_scaling import (
    POST_QLD_CAP,
    PRE_QLD_CAP,
    QLD_FIRST_MONTH,
    Calibration,
    Policy,
    VarianceScalingError,
    calibrate_coefficients,
    exposure,
    monthly_variances,
    nasdaq_proxy_returns,
    weights_for_exposure,
)
from scripts.run_routing_multi import daily_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/next_experiments"
SPEC = ROOT / "research/next_experiments/next_hypotheses_2026-10-03.md"
TRAIN_FIRST = pd.Period("1985-01", freq="M")
TRAIN_LAST = pd.Period("1999-12", freq="M")
EVALUATION_FIRST = pd.Period("2000-01", freq="M")
EVALUATION_LAST = pd.Period("2025-12", freq="M")
POLICIES: tuple[Policy, ...] = ("V0", "V1", "V2")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _calibration_record(calibration: Calibration) -> dict[str, str | float]:
    return {
        "policy": calibration.policy,
        "cap": calibration.cap,
        "exponent": calibration.exponent,
        "constant": calibration.constant,
        "target_mean_after_clipping": calibration.target_mean,
        "training_mean_after_clipping": calibration.achieved_mean,
        "training_mean_error": calibration.mean_error,
        "training_exposure_min": calibration.minimum_exposure,
        "training_exposure_max": calibration.maximum_exposure,
    }


def _source_lineage(
    daily: LearningDaily,
    signal_months: tuple[pd.Period, ...],
) -> dict[str, int]:
    closes = pd.DatetimeIndex(daily.sources.index)
    us_months = closes.tz_convert("America/New_York").tz_localize(None).to_period("M")
    included = us_months.isin(pd.PeriodIndex(signal_months, freq="M"))
    counts = daily.sources.loc[included, "QQQ"].value_counts()
    return {str(source): int(count) for source, count in counts.items()}


def prepare() -> None:
    """Generate H3 schedules and diagnostics without portfolio replays."""
    daily = learning_daily()
    training_fundings = fundings(
        str(TRAIN_FIRST.start_time.date()),
        str(TRAIN_LAST.start_time.date()),
    )
    evaluation_fundings = fundings(
        str(EVALUATION_FIRST.start_time.date()),
        str(EVALUATION_LAST.start_time.date()),
    )
    training = monthly_variances(
        nasdaq_proxy_returns(daily_inputs()),
        training_fundings,
    )
    evaluation = monthly_variances(
        daily.returns["QQQ"],
        evaluation_fundings,
    )
    if len(training) != 180 or len(evaluation) != 312:
        detail = "expected 180 training and 312 evaluation signals, got {} and {}".format(
            len(training),
            len(evaluation),
        )
        raise VarianceScalingError(detail)
    first_evaluation_funding = evaluation[0].funding_at_kst
    if (
        max(signal.last_signal_close_kst for signal in training)
        >= first_evaluation_funding
        or max(signal.month for signal in training) >= EVALUATION_FIRST
    ):
        raise VarianceScalingError(
            "calibration information must be strictly pre-evaluation"
        )

    coefficients = calibrate_coefficients(
        [signal.variance for signal in training]
    )
    schedules: dict[str, dict[str, dict[str, float]]] = {
        policy: {} for policy in POLICIES
    }
    diagnostics: list[dict[str, str | float | int | bool | pd.Timestamp | None]] = []
    for signal in evaluation:
        month_text = str(signal.month)
        month = signal.month
        variance = signal.variance
        qld_eligible = month >= QLD_FIRST_MONTH
        cap = POST_QLD_CAP if qld_eligible else PRE_QLD_CAP
        for policy in POLICIES:
            target = exposure(policy, variance, month, coefficients)
            schedules[policy][month_text] = weights_for_exposure(
                target, qld_eligible
            )
            calibration = (
                None if policy == "V0" else coefficients.select(policy, cap)
            )
            diagnostics.append({
                "month": month_text,
                "policy": policy,
                "funding_at_kst": signal.funding_at_kst,
                "sample_month": str(signal.sample_month),
                "last_signal_close_kst": signal.last_signal_close_kst,
                "daily_observations": signal.observations,
                "sample_variance_ddof1": variance,
                "exposure_cap": cap,
                "target_exposure": target,
                "at_cap": bool(np.isclose(target, cap)),
                "calibration_constant": (
                    None if calibration is None else calibration.constant
                ),
            })

    calibrations = {
        "V1_L1": _calibration_record(coefficients.v1_l1),
        "V1_L1.5": _calibration_record(coefficients.v1_l15),
        "V2_L1": _calibration_record(coefficients.v2_l1),
        "V2_L1.5": _calibration_record(coefficients.v2_l15),
    }
    provenance = {
        "generated_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "spec_sha256": _sha256(SPEC),
        "strategy_sha256": _sha256(
            ROOT / "src/omq/strategies/variance_scaling.py"
        ),
        "input_sha256": {
            "data/raw/long_history.parquet": _sha256(
                ROOT / "data/raw/long_history.parquet"
            ),
            "data/raw/crsp_etf_daily.parquet": _sha256(
                ROOT / "data/raw/crsp_etf_daily.parquet"
            ),
        },
        "signal_contract": (
            "latest completely observed prior US calendar month daily "
            "total-return sample variance, ddof=1; Nasdaq proxy in "
            "1985-1999 calibration and QQQ in 2000-2025 evaluation"
        ),
        "training_proxy_definition": (
            "cap-weighted total return of CRSP Nasdaq-listed ordinary common "
            "shares; this is a Nasdaq-market proxy, not the QQQ index"
        ),
        "training_decision_range": [str(TRAIN_FIRST), str(TRAIN_LAST)],
        "evaluation_decision_range": [str(EVALUATION_FIRST), str(EVALUATION_LAST)],
        "training_signals": len(training),
        "evaluation_signals": len(evaluation),
        "last_training_signal_close_kst": max(
            signal.last_signal_close_kst for signal in training
        ).isoformat(),
        "first_evaluation_funding_kst": first_evaluation_funding.isoformat(),
        "training_variance_range": [
            min(signal.variance for signal in training),
            max(signal.variance for signal in training),
        ],
        "training_qqq_source_lineage": {
            "nasdaq_proxy": sum(signal.observations for signal in training)
        },
        "evaluation_qqq_source_lineage": _source_lineage(
            daily, tuple(signal.sample_month for signal in evaluation)
        ),
        "calibrations": calibrations,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    _ = (OUT / "h3_schedules.json").write_text(
        json.dumps(schedules, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    pd.DataFrame(diagnostics).to_parquet(
        OUT / "h3_diagnostics.parquet", index=False
    )
    _ = (OUT / "h3_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(f"wrote H3 variance-scaling artifacts: {OUT}")


def main() -> None:
    if "--help" in sys.argv[1:]:
        print(__doc__)
        return
    if sys.argv[1:]:
        raise SystemExit(f"unknown arguments: {sorted(sys.argv[1:])}")
    prepare()


if __name__ == "__main__":
    main()
