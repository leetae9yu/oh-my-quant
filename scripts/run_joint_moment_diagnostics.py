"""Execute the registered supplementary fixed-vector moment-score diagnostic."""

from pathlib import Path

import numpy as np
import pandas as pd

from omq.research.conditional_inputs import learning_daily
from omq.research.currency_risk import compustat_usdkrw, preceding_fx
from omq.research.risk_joint_moments import joint_moment_forecasts
from omq.research.risk_program_inputs import ASSETS
from scripts.run_risk_benchmark import _era_frames

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/risk_lab"
OUT = ROOT / "research/risk_lab"


def main() -> None:
    daily = learning_daily()
    closes = pd.DatetimeIndex(daily.returns.index)
    usd = pd.DataFrame(
        np.log1p(daily.returns.loc[:, list(ASSETS)].to_numpy(dtype=float)),
        index=closes, columns=list(ASSETS),
    )
    fx = preceding_fx(
        compustat_usdkrw(pd.read_parquet(ROOT / "data/raw/fx_gbp_daily_h2.parquet")), closes,
    ).levels
    change = pd.Series(np.log(fx.to_numpy(dtype=float)), index=closes).diff()
    krw = usd.add(change, axis=0)
    common = usd.notna().all(axis=1) & krw.notna().all(axis=1)
    first = int(np.flatnonzero(closes.tz_convert("America/New_York").year >= 2000).item(0))
    if not common.iloc[first - 504:].all():
        raise RuntimeError("Joint diagnostic would compress the registered evaluation calendar")
    records = pd.concat([
        joint_moment_forecasts(frame.loc[common], currency, closes[first - 1])
        for currency, frame in (("USD", usd), ("KRW", krw))
    ], ignore_index=True)
    records.to_parquet(LOCAL / "joint_moment_forecasts.parquet", index=False)
    observed = records.loc[records.label_end.notna()].copy()
    observed["covariance_failure"] = observed.status.ne("complete")
    summary = _era_frames(observed).groupby(
        ["currency", "model", "horizon", "era"], observed=True,
    ).agg(
        observations=("score", "size"), scored=("score", "count"),
        covariance_failures=("covariance_failure", "sum"),
        mean_moment_score=("score", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "joint_moment_score_summary.csv", index=False)
    print(
        f"JOINT MOMENT DIAGNOSTIC COMPLETE forecasts={len(records)} "
        f"scored={int(records.score.notna().sum())} failures={int(observed.covariance_failure.sum())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
