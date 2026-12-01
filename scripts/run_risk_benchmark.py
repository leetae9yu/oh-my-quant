"""Run the frozen six-model risk benchmark without portfolio backtests.

Usage: uv run python -m scripts.run_risk_benchmark [--output PATH] [--fx PATH]
Writes licensed row-level records and local aggregates under data/processed/risk_lab/.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
import pyarrow as pa
import pyarrow.parquet as pq

from omq.research.conditional_inputs import learning_daily
from omq.research.currency_risk import compustat_usdkrw, preceding_fx
from omq.research.risk_calibration import (
    coverage_diagnostics,
    es_calibration_moment,
    nonoverlap_sensitivity,
)
from omq.research.risk_forecasts import ForecastRequest, forecast_target

ROOT: Final = Path(__file__).resolve().parents[1]
OUTPUT: Final = ROOT / "data/processed/risk_lab"
FX: Final = ROOT / "data/raw/fx_gbp_daily_h2.parquet"
GROUPS: Final = ["target", "currency", "model", "horizon", "alpha", "era"]


def _era_frames(frame: pd.DataFrame) -> pd.DataFrame:
    origins = pd.DatetimeIndex(frame["label_end"]).tz_convert("America/New_York")
    masks = {
        "full": np.ones(len(frame), dtype=np.bool_),
        "2000_2012": (origins.year >= 2000) & (origins.year <= 2012),
        "2013_2025": (origins.year >= 2013) & (origins.year <= 2025),
        "actual_2007_06": origins.tz_localize(None) >= pd.Timestamp("2007-06-01"),
        "stress_2000_2002": origins.year.isin((2000, 2001, 2002)),
        "stress_2008_2009": origins.year.isin((2008, 2009)),
        "stress_2020": origins.year == 2020,
        "stress_2022": origins.year == 2022,
    }
    parts = [
        frame.loc[mask].assign(era=era)
        for era, mask in masks.items()
        if np.count_nonzero(mask)
    ]
    return pd.concat(parts, ignore_index=True)


def _scored(frame: pd.DataFrame) -> pd.DataFrame:
    observed = frame.loc[frame["y"].notna()].copy()
    hit = (observed["y"] <= observed["q"]).astype(float)
    observed["pinball"] = (
        hit - observed["alpha"]
    ) * (observed["q"] - observed["y"])
    observed["fz"] = observed["pinball"] + np.exp(observed["e"]) * (
        observed["e"]
        - observed["q"]
        + hit * (observed["q"] - observed["y"]) / observed["alpha"]
        - 1
    )
    residual = observed["y"] - observed["mean"]
    observed["qlike"] = np.log(observed["var"]) + residual * residual / observed["var"]
    return observed


def _score_aggregates(scored: pd.DataFrame) -> pd.DataFrame:
    eras = _era_frames(scored)
    return (
        eras.groupby(GROUPS, observed=True)
        .agg(
            observations=("y", "size"),
            mean_pinball=("pinball", "mean"),
            mean_fz=("fz", "mean"),
            mean_qlike=("qlike", "mean"),
        )
        .reset_index()
    )


def _calibration_aggregates(scored: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, str | float | int | bool]] = []
    for _keys, group in _era_frames(scored).groupby(GROUPS, observed=True):
        y = group["y"].to_numpy(dtype=np.float64)
        q = group["q"].to_numpy(dtype=np.float64)
        horizon = int(group["horizon"].iloc[0])
        origin_indices = group["origin_index"].to_numpy(dtype=np.int64)
        included = origin_indices % horizon == 0
        diagnostics = asdict(
            coverage_diagnostics(y[included], q[included], float(group["alpha"].iloc[0]))
        )
        sensitivity = nonoverlap_sensitivity(
            y, q, horizon, origin_indices,
        )
        row: dict[str, str | float | int | bool] = {
            "target": str(group["target"].iloc[0]),
            "currency": str(group["currency"].iloc[0]),
            "model": str(group["model"].iloc[0]),
            "horizon": int(group["horizon"].iloc[0]),
            "alpha": float(group["alpha"].iloc[0]),
            "era": str(group["era"].iloc[0]),
        }
        row.update(diagnostics)
        row.update({
            "es_calibration_moment": es_calibration_moment(
                y[included],
                q[included],
                group["e"].to_numpy(dtype=np.float64)[included],
                float(group["alpha"].iloc[0]),
            ),
            "nonoverlap_primary_rate": sensitivity.primary_rate,
            "offset_rate_min": sensitivity.minimum_rate,
            "offset_rate_max": sensitivity.maximum_rate,
            "offset_rates": ",".join(map(str, sensitivity.offset_rates)),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def _monthly_pairs(scored: pd.DataFrame) -> pd.DataFrame:
    primary = scored.loc[
        (scored["horizon"] == 1) & (scored["alpha"] == 0.05)
    ].copy()
    primary["month"] = (
        pd.DatetimeIndex(primary["label_end"])
        .tz_convert("America/New_York")
        .tz_localize(None)
        .to_period("M")
        .astype(str)
    )
    monthly = (
        primary.groupby(["target", "currency", "model", "month"], observed=True)["fz"]
        .mean()
        .unstack("model")
    )
    comparisons = monthly.drop(columns="N252").sub(monthly["N252"], axis=0)
    stacked = comparisons.stack()
    paired = pd.DataFrame({"paired_loss": stacked}).reset_index()
    return paired.rename(columns={"model": "treatment_model"})


def prepare(output: Path, fx_path: Path) -> None:
    """Build complete records, aggregates, and parent-owned inference inputs."""
    daily = learning_daily()
    closes = pd.DatetimeIndex(daily.returns.index)
    simple = daily.returns.loc[:, ["SPY", "QQQ", "GLD", "BIL"]]
    usd = pd.DataFrame(
        np.log1p(simple.to_numpy(dtype=float)),
        index=simple.index,
        columns=simple.columns,
    )
    raw_fx = pd.read_parquet(fx_path)
    fx = preceding_fx(compustat_usdkrw(raw_fx), closes).levels
    fx_log_return = pd.Series(
        np.log(fx.to_numpy(dtype=float)), index=fx.index
    ).diff()
    krw = usd.add(fx_log_return, axis=0)
    common = usd.notna().all(axis=1) & krw.notna().all(axis=1)
    first_target = int(np.flatnonzero(closes.tz_convert("America/New_York").year >= 2000)[0])
    if not common.iloc[first_target - 504:].all():
        raise RuntimeError("Missing FX/return sessions would compress a registered forecast horizon")
    first_origin = closes[first_target - 1]
    usd, krw = usd.loc[common], krw.loc[common]
    sources = daily.sources.loc[common, ["SPY", "QQQ", "GLD", "BIL"]]
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "forecast_records.parquet"
    writer: pq.ParquetWriter | None = None
    score_parts: list[pd.DataFrame] = []
    calibration_parts: list[pd.DataFrame] = []
    monthly_parts: list[pd.DataFrame] = []
    try:
        for currency, panel, suffix in (
            ("USD", usd, "return=log_total_return"),
            ("KRW", krw, "return=log_total_return;fx=strict_preceding_wrds"),
        ):
            for target in panel.columns:
                forecast = forecast_target(ForecastRequest(
                    panel[target],
                    str(target),
                    currency,
                    sources[target],
                    suffix,
                    first_origin,
                ))
                years = pd.DatetimeIndex(forecast["origin"]).tz_convert("America/New_York").year
                forecast = forecast.loc[years <= 2025].copy()
                forecast["origin_index"] = pd.factorize(forecast["origin"], sort=True)[0]
                table = pa.Table.from_pandas(forecast, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(record_path, table.schema)
                writer.write_table(table)
                scored = _scored(forecast)
                score_parts.append(_score_aggregates(scored))
                calibration_parts.append(_calibration_aggregates(scored))
                monthly_parts.append(_monthly_pairs(scored))
    finally:
        if writer is not None:
            writer.close()
    pd.concat(score_parts, ignore_index=True).to_parquet(
        output / "score_aggregates.parquet", index=False
    )
    pd.concat(calibration_parts, ignore_index=True).to_parquet(
        output / "calibration_aggregates.parquet", index=False
    )
    pd.concat(monthly_parts, ignore_index=True).to_parquet(
        output / "monthly_paired_losses.parquet", index=False
    )
    print(f"wrote frozen risk benchmark artifacts to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--fx", type=Path, default=FX)
    arguments = parser.parse_args()
    prepare(arguments.output, arguments.fx)


if __name__ == "__main__":
    main()
