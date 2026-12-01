"""Pickle-free, fingerprinted native market persistence."""

import hashlib
import json
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from omq.engine.portfolio_dca import PortfolioMarket
from omq.research.adaptive_market_inputs import OUTPUT, MarketDataError, utc_ns
from omq.research.adaptive_types import ASSETS, AdaptiveMarketBundle, AssetBlackout, CashPayout

type Json = str | int | float | bool | None | list[Json] | dict[str, Json]
VERSION: Final = 1


def _timestamps(values: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, unit="ns", utc=True)).tz_convert("Asia/Seoul")


def persist_bundle(
    bundle: AdaptiveMarketBundle, audit: dict[str, Json], output_dir: Path,
) -> None:
    native = bundle.native
    keys = sorted(native.payment)
    arrays = {
        "assets": np.asarray(ASSETS, dtype="U"),
        "closes_ns": utc_ns(native.closes),
        "price": native.price, "dividend": native.dividend,
        "fx_index": native.fx_index, "fx_values": native.fx_values, "fx_close": native.fx_close,
        "share_multipliers": bundle.share_multipliers,
        "learning_usd": bundle.learning_usd, "learning_krw": bundle.learning_krw,
        "actual_mask": bundle.actual_mask, "proxy_learning": bundle.proxy_learning,
        "payment_rows": np.asarray([k[0] for k in keys], dtype="i8"),
        "payment_assets": np.asarray([k[1] for k in keys], dtype="i8"),
        "payment_ns": np.asarray([native.payment[k].value for k in keys], dtype="i8"),
        "payout_assets": np.asarray([ASSETS.index(p.ticker) for p in bundle.payouts], dtype="i8"),
        "payout_ex_ns": np.asarray([p.ex_at_kst.value for p in bundle.payouts], dtype="i8"),
        "payout_pay_ns": np.asarray([p.pay_at_kst.value for p in bundle.payouts], dtype="i8"),
        "payout_amount": np.asarray([p.amount_usd for p in bundle.payouts], dtype="f8"),
        "payout_type": np.asarray([p.source_type for p in bundle.payouts], dtype="U"),
        "blackout_assets": np.asarray([ASSETS.index(b.ticker) for b in bundle.blackouts], dtype="i8"),
        "blackout_known_ns": np.asarray([b.known_at_kst.value for b in bundle.blackouts], dtype="i8"),
        "blackout_until_ns": np.asarray([b.blocked_until_kst.value for b in bundle.blackouts], dtype="i8"),
        "blackout_ex_ns": np.asarray([b.ex_at_kst.value for b in bundle.blackouts], dtype="i8"),
        "blackout_source": np.asarray([b.source for b in bundle.blackouts], dtype="U"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "market.npz"
    np.savez_compressed(path, allow_pickle=False, **arrays)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    schema = {
        "version": VERSION, "assets": list(ASSETS), "timezone": "Asia/Seoul",
        "timestamp_encoding": "UTC nanoseconds", "npz_sha256": digest,
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()},
    }
    (output_dir / "market.schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    (output_dir / "market.audit.json").write_text(
        json.dumps({**audit, "npz_sha256": digest}, indent=2, allow_nan=False) + "\n",
    )


def load_adaptive_market(output_dir: Path = OUTPUT) -> AdaptiveMarketBundle:
    """Load only the versioned numeric/Unicode NPZ, never Python objects."""
    schema = json.loads((output_dir / "market.schema.json").read_text())
    path = output_dir / "market.npz"
    if (
        schema["version"] != VERSION or tuple(schema["assets"]) != ASSETS
        or hashlib.sha256(path.read_bytes()).hexdigest() != schema["npz_sha256"]
    ):
        raise MarketDataError("Market schema/version/assets or NPZ fingerprint mismatch")
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(schema["arrays"]):
            raise MarketDataError("Market array set differs from schema")
        for name in saved.files:
            expected = schema["arrays"][name]
            if list(saved[name].shape) != expected["shape"] or str(saved[name].dtype) != expected["dtype"]:
                raise MarketDataError(f"Market array differs from schema: {name}")
        closes = _timestamps(saved["closes_ns"])
        if tuple(saved["assets"]) != ASSETS or not closes.is_monotonic_increasing or closes.has_duplicates:
            raise MarketDataError("Invalid persisted market axes")
        shape = (len(closes), len(ASSETS))
        for name in (
            "price", "dividend", "share_multipliers", "learning_usd", "learning_krw",
            "actual_mask", "proxy_learning",
        ):
            if saved[name].shape != shape:
                raise MarketDataError(f"Misaligned persisted matrix: {name}")
        payments = {
            (int(t), int(j)): pay for t, j, pay in zip(
                saved["payment_rows"], saved["payment_assets"],
                _timestamps(saved["payment_ns"]), strict=True,
            )
        }
        native = PortfolioMarket(
            closes, ASSETS, saved["price"], saved["dividend"], payments,
            saved["fx_index"], saved["fx_values"], saved["fx_close"],
        )
        payouts = tuple(
            CashPayout(ASSETS[int(j)], ex, pay, float(amount), str(kind))
            for j, ex, pay, amount, kind in zip(
                saved["payout_assets"], _timestamps(saved["payout_ex_ns"]),
                _timestamps(saved["payout_pay_ns"]), saved["payout_amount"],
                saved["payout_type"], strict=True,
            )
        )
        blackouts = tuple(
            AssetBlackout(ASSETS[int(j)], known, until, ex, str(source))
            for j, known, until, ex, source in zip(
                saved["blackout_assets"], _timestamps(saved["blackout_known_ns"]),
                _timestamps(saved["blackout_until_ns"]), _timestamps(saved["blackout_ex_ns"]),
                saved["blackout_source"], strict=True,
            )
        )
        return AdaptiveMarketBundle(
            native, saved["share_multipliers"], saved["learning_usd"], saved["learning_krw"],
            saved["actual_mask"], saved["proxy_learning"], payouts, blackouts,
        )
