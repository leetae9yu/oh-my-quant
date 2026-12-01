"""Prepare C/D common forecasts and the frozen C2 training-only FX rule."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from omq.research.cash_risk_inputs import fx_conversion_rule, prepare_cash_forecasts
from omq.research.conditional_inputs import holding_panel, learning_daily

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data/processed/risk_lab"


def main() -> None:
    forecasts = prepare_cash_forecasts(LOCAL / "allocation_inputs.npz")
    records = tuple(forecasts.values())
    rule = fx_conversion_rule(
        pd.read_parquet(ROOT / "data/raw/fx_gbp_daily_h2.parquet"),
        holding_panel(learning_daily()).funding,
        pd.read_parquet(ROOT / "data/raw/fx_gbp_daily_c2_warmup.parquet"),
    )
    missing = set(forecasts) - set(rule.variances)
    if missing:
        raise ValueError(f"C2 missing signal months: {sorted(missing)}")
    np.savez_compressed(
        LOCAL / "cash_forecasts.npz",
        month=np.asarray(list(forecasts)),
        funding_ns=np.asarray([r.funding.value for r in records], dtype=np.int64),
        mean=np.stack([r.mean for r in records]),
        covariance=np.stack([r.covariance for r in records]),
        volatility_cap=np.asarray([r.volatility_cap for r in records]),
        desired=np.stack([r.desired for r in records]),
        joint=np.stack([r.joint for r in records]),
        independent=np.stack([r.independent for r in records]),
    )
    (LOCAL / "fx_conversion_rule.json").write_text(
        json.dumps(asdict(rule), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(f"C/D PREPARATION COMPLETE months={len(records)} C2_constant={rule.constant_fraction}", flush=True)


if __name__ == "__main__":
    main()
