"""Serialization contract for parent-owned F1/F2 native replay integration."""

import hashlib
import json
from pathlib import Path
from typing import Final

import numpy as np

from omq.research.retail_market import RetailMarket, load_retail_market
from omq.strategies.retail_allocations import (
    FIRST_MONTH,
    LAST_MONTH,
    PreparedRetailSchedule,
    prepare_retail_schedules,
)

type JsonScalar = str | float | int | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
SOURCE_FILES: Final = (
    "retail_universe_daily.parquet",
    "retail_universe_distributions.parquet",
    "retail_universe_symbols.json",
    "retail_universe_name_history.parquet",
    "fx_gbp_daily.parquet",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _schema() -> dict[str, JsonValue]:
    return {
        "version": "retail-risk-program-v1",
        "evaluation_months": [FIRST_MONTH, LAST_MONTH],
        "asset_order": [
            "SPY", "QQQ", "GLD", "BIL", "TLT", "IEF", "IWM", "EFA",
        ],
        "portfolios": {
            "F1_BASE_MONTHLY": "SPY/QQQ/GLD monthly",
            "F1_EXPANDED_MONTHLY": "SPY/QQQ/GLD/TLT/IEF/IWM/EFA monthly",
            "F2_EXPANDED_WEEKLY": "expanded universe Monday 09:00 KST",
        },
        "estimator": {
            "observations": 252,
            "returns": "completed daily USD total returns",
            "risky_mix": "inverse sample volatility, ddof=1",
            "covariance": "50:50 sample covariance and its diagonal",
            "risk_budget": "0.9 times contemporaneous SPY sample volatility",
            "exposure": "largest feasible value in [0,1], residual BIL",
        },
        "timing": {
            "decision_timezone": "Asia/Seoul",
            "monthly": "first KST weekday 09:00",
            "weekly": "Monday 09:00 KST",
            "signal_cutoff": "last completed US close strictly before decision",
            "execution": "first actual US close after decision",
            "funding": "monthly KRW 500000; decisions do not create deposits",
        },
        "market_arrays": {
            "closes_ns": "[close], UTC epoch nanoseconds",
            "economic_price_usd": "[close,asset], current-share-equivalent",
            "actual_price_usd": "[close,asset], unadjusted per-share close",
            "share_multiplier": "[close,asset], apply before close valuation",
            "total_returns/price_returns/dividend_returns": "[close,asset]",
            "fx_close_krw_per_usd": "[close]",
        },
        "whole_share_rule": (
            "actual_price_usd must price fills and share_multiplier must update "
            "holdings through the native executor's share_multipliers argument; "
            "fractional cash-in-lieu is an action-close execution approximation"
        ),
    }


def _target_payload(
    schedule: PreparedRetailSchedule,
) -> dict[str, JsonValue]:
    return {
        "frequency": schedule.frequency,
        "risky_assets": list(schedule.risky_assets),
        "decision_dates": [date.isoformat() for date in schedule.decision_dates],
        "targets": {
            date.isoformat(): dict(target)
            for date, target in schedule.targets.items()
        },
    }


def _diagnostic_payload(
    schedule: PreparedRetailSchedule,
) -> list[dict[str, JsonValue]]:
    return [
        {
            "portfolio": row.portfolio,
            "decision_at_kst": row.decision_at_kst.isoformat(),
            "prior_close_at_kst": row.prior_close_at_kst.isoformat(),
            "window_start_at_kst": row.window_start_at_kst.isoformat(),
            "observations": row.observations,
            "risk_cap_daily": row.risk_cap_daily,
            "forecast_risk_daily": row.forecast_risk_daily,
            "risky_exposure": row.risky_exposure,
            "inverse_volatility_weights": list(row.inverse_volatility_weights),
            "covariance": row.covariance.tolist(),
            "weights": dict(row.weights),
        }
        for row in schedule.audits
    ]


def _market_audit(
    market: RetailMarket,
    root: Path,
) -> dict[str, JsonValue]:
    raw = root / "data/raw"
    return {
        "source_sha256": {
            name: _sha256(raw / name)
            for name in SOURCE_FILES
        },
        "permnos": dict(market.permnos),
        "source_daily_rows": market.source_daily_rows,
        "source_distribution_rows": market.source_distribution_rows,
        "common_closes": len(market.native.closes),
        "first_close_kst": market.native.closes[0].isoformat(),
        "last_close_kst": market.native.closes[-1].isoformat(),
        "corporate_actions": [
            {
                "ticker": row.ticker,
                "effective_close_kst": row.effective_close_kst.isoformat(),
                "price_factor": row.price_factor,
                "share_multiplier": row.share_multiplier,
                "retx": row.retx,
            }
            for row in market.corporate_actions
        ],
        "price_audits": [
            {
                "ticker": row.ticker,
                "observations": row.observations,
                "first_close_kst": row.first_close_kst.isoformat(),
                "last_close_kst": row.last_close_kst.isoformat(),
                "max_retx_error": row.max_retx_error,
                "max_retx_error_close_kst": (
                    row.max_retx_error_close_kst.isoformat()
                ),
                "distributions": row.distributions,
            }
            for row in market.audits
        ],
        "whole_share_native_compatible": not market.corporate_actions,
        "limitation": (
            "BIL corporate action requires the parent replay integration to " +
            "apply share_multiplier while filling at actual_price_usd"
            if market.corporate_actions else None
        ),
    }


def write_retail_artifacts(
    output: Path,
    market: RetailMarket,
    root: Path,
) -> None:
    """Write parent-consumable arrays, schedules, timing, and audit evidence."""
    schedules = prepare_retail_schedules(market)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "retail_market.npz",
        tickers=np.asarray(market.native.tickers),
        closes_ns=np.asarray([date.value for date in market.native.closes], dtype=np.int64),
        economic_price_usd=market.native.price,
        actual_price_usd=market.actual_price_usd,
        total_returns=market.total_returns,
        price_returns=market.price_returns,
        dividend_returns=market.native.dividend,
        share_multiplier=market.share_multiplier,
        fx_close_krw_per_usd=market.native.fx_close,
    )
    _ = (output / "retail_program.schema.json").write_text(
        json.dumps(_schema(), indent=2, sort_keys=True) + "\n",
    )
    _ = (output / "retail_schedules.json").write_text(
        json.dumps(
            {
                name: _target_payload(schedule)
                for name, schedule in schedules.items()
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
    )
    diagnostics = [
        row
        for schedule in schedules.values()
        for row in _diagnostic_payload(schedule)
    ]
    _ = (output / "retail_decisions.jsonl").write_text(
        "".join(
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
            for row in diagnostics
        ),
    )
    _ = (output / "retail_market_audit.json").write_text(
        json.dumps(
            _market_audit(market, root),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n",
    )


def prepare_retail_artifacts(output: Path, root: Path) -> None:
    """Load immutable local sources and prepare artifacts without any replay."""
    write_retail_artifacts(output, load_retail_market(root), root)
