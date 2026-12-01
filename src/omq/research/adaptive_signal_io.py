"""Pickle-free local signal caches with source and market fingerprints."""

import hashlib
import json
from pathlib import Path
from typing import Literal, TypedDict, cast

import numpy as np
import pandas as pd
from numpy.lib.npyio import NpzFile

from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_types import Array, Mask, ModelFitAudit, PreparedSignals


class StoredAudit(TypedDict):
    model: str
    fit_at_kst: str
    first_origin_kst: str
    latest_label_kst: str
    origins: int
    rows: int
    detail: str


class StoredSignal(TypedDict):
    name: str
    forecast_names: list[str]
    fit_audits: list[StoredAudit]


class CompleteCache(TypedDict):
    status: Literal["complete"]
    fingerprint: str
    npz_sha256: str
    signals: list[StoredSignal]


class FailedCache(TypedDict):
    status: Literal["failed"]
    fingerprint: str
    operation: str
    detail: str


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preparation_fingerprint(root: Path) -> str:
    files = sorted({
        *root.glob("src/omq/research/adaptive_prediction*.py"),
        *root.glob("src/omq/research/adaptive_allocation*.py"),
        *(root / f"src/omq/research/adaptive_{part}.py" for part in (
            "types", "math", "features", "feedback", "registry", "signal_io",
        )),
        root / "scripts/prepare_adaptive_signals.py",
        root / "uv.lock", root / "pyproject.toml",
        *(root / f"research/adaptive_models/{name}.md" for name in (
            "model_catalog", "preregistered_strategy_program",
            "implementation_clarifications", "execution_contract",
        )),
    })
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(bytes.fromhex(file_digest(path)))
    digest.update(bytes.fromhex(file_digest(root / "data/processed/adaptive_models/market.npz")))
    return digest.hexdigest()


def save_signals(
    directory: Path, pair: tuple[PreparedSignals, PreparedSignals], fingerprint: str,
) -> None:
    directory = directory / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    model = pair[0].name
    arrays: dict[str, Array | Mask] = {}
    metadata: list[StoredSignal] = []
    for arm, signal in enumerate(pair):
        arrays.update({
            f"{arm}_weights": signal.weights, f"{arm}_computed": signal.computed,
            f"{arm}_ready": signal.ready,
        })
        for name, values in signal.forecasts.items():
            arrays[f"{arm}_forecast_{name}"] = values
        metadata.append({
            "name": signal.name, "forecast_names": list(signal.forecasts),
            "fit_audits": [
                {
                    "model": audit.model, "fit_at_kst": str(audit.fit_at_kst),
                    "first_origin_kst": str(audit.first_origin_kst),
                    "latest_label_kst": str(audit.latest_label_kst),
                    "origins": audit.origins, "rows": audit.rows, "detail": audit.detail,
                } for audit in signal.fit_audits
            ],
        })
    temporary = directory / f"{model}.tmp.npz"
    np.savez_compressed(temporary, allow_pickle=False, **arrays)
    destination = directory / f"{model}.npz"
    _ = temporary.replace(destination)
    marker = directory / f"{model}.json"
    _ = marker.write_text(json.dumps({
        "status": "complete", "fingerprint": fingerprint,
        "npz_sha256": file_digest(destination), "signals": metadata,
    }, indent=2) + "\n")


def load_signals(directory: Path, model: str, fingerprint: str) -> tuple[PreparedSignals, PreparedSignals]:
    # Sidecars and array dtypes are produced exclusively by this module.
    directory = directory / fingerprint
    metadata = directory / f"{model}.json"
    if not metadata.exists():
        raise AdaptiveNumericalError(model, "signal preparation incomplete or fingerprint changed")
    marker = cast(CompleteCache | FailedCache, json.loads(metadata.read_text()))
    if marker["status"] != "complete" or marker["fingerprint"] != fingerprint:
        raise AdaptiveNumericalError(model, "signal preparation incomplete or fingerprint changed")
    path = directory / f"{model}.npz"
    if file_digest(path) != marker["npz_sha256"]:
        raise AdaptiveNumericalError(model, "signal archive checksum mismatch")
    result: list[PreparedSignals] = []
    with cast(NpzFile, np.load(path, allow_pickle=False)) as archive:
        for arm, record in enumerate(marker["signals"]):
            result.append(PreparedSignals(
                record["name"], cast(Array, archive[f"{arm}_weights"]), cast(Mask, archive[f"{arm}_computed"]),
                cast(Mask, archive[f"{arm}_ready"]),
                {name: cast(Array, archive[f"{arm}_forecast_{name}"]) for name in record["forecast_names"]},
                tuple(ModelFitAudit(
                    audit["model"], pd.Timestamp(audit["fit_at_kst"]),
                    pd.Timestamp(audit["first_origin_kst"]), pd.Timestamp(audit["latest_label_kst"]),
                    audit["origins"], audit["rows"], audit["detail"],
                ) for audit in record["fit_audits"]),
            ))
    if len(result) != 2:
        raise AdaptiveNumericalError(model, "expected one treatment and one primary control")
    return result[0], result[1]


def cache_status(directory: Path, model: str, fingerprint: str) -> Literal["complete", "failed", "missing"]:
    marker = directory / fingerprint / f"{model}.json"
    if not marker.exists():
        return "missing"
    record = cast(CompleteCache | FailedCache, json.loads(marker.read_text()))
    if record["fingerprint"] != fingerprint:
        return "missing"
    if record["status"] == "complete":
        return "complete"
    if record["status"] == "failed":
        return "failed"
    raise AdaptiveNumericalError(model, "unknown cache status")
