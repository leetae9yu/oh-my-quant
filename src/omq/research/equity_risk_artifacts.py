"""Fingerprinted, resumable local artifacts for annual E1-E3 fits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, override

import polars as pl

from omq.research.equity_risk_data import CutoffAudit

STATE_VERSION: Final = "equity_risk_fit_v1"


@dataclass(frozen=True, slots=True)
class ArtifactPaths:
    """Local licensed outputs and publishable aggregate destinations."""

    local_root: Path
    public_root: Path

    def prediction(self, year: int) -> Path:
        return self.local_root / "predictions" / f"{year}.parquet"

    def state(self, year: int) -> Path:
        return self.local_root / "annual_state" / f"{year}.json"

    def stamp(self, year: int) -> Path:
        return self.local_root / "annual_state" / f"{year}.sha256"

    def audit(self, year: int) -> Path:
        return self.local_root / "annual_state" / f"{year}.audit.csv"


@dataclass(frozen=True, slots=True)
class Fingerprint:
    """Exact annual input, code, and preregistration fingerprints."""

    combined: str
    input_files: tuple[tuple[str, str], ...]
    code_files: tuple[tuple[str, str], ...]
    specification: str


@dataclass(frozen=True, slots=True)
class AnnualState:
    """One completed, skipped, or failed annual fit record."""

    year: int
    status: str
    fingerprint: Fingerprint
    audit: CutoffAudit | None = None
    failure: str | None = None


@dataclass(frozen=True, slots=True)
class EquityRiskArtifactError(RuntimeError):
    """Raised when a fingerprint source or artifact write is invalid."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def file_sha256(path: Path) -> str:
    """Hash one file without loading it into memory."""
    if not path.is_file():
        raise EquityRiskArtifactError(f"fingerprint source does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def build_fingerprint(
    input_paths: tuple[Path, ...],
    code_paths: tuple[Path, ...],
    specification_path: Path,
) -> Fingerprint:
    """Hash every annual panel shard, owned code file, and frozen specification."""
    inputs = tuple((str(path), file_sha256(path)) for path in input_paths)
    code = tuple((str(path), file_sha256(path)) for path in code_paths)
    specification = file_sha256(specification_path)
    digest = hashlib.sha256()
    digest.update(STATE_VERSION.encode())
    for name, value in (*inputs, *code):
        digest.update(name.encode())
        digest.update(value.encode())
    digest.update(specification.encode())
    return Fingerprint(digest.hexdigest(), inputs, code, specification)


def is_resumable(
    paths: ArtifactPaths,
    year: int,
    fingerprint: Fingerprint,
) -> bool:
    """Return whether both prediction and exact fingerprint stamp exist."""
    prediction = paths.prediction(year)
    stamp = paths.stamp(year)
    return (
        prediction.is_file()
        and stamp.is_file()
        and stamp.read_text(encoding="utf-8").strip() == fingerprint.combined
    )


def write_predictions(
    paths: ArtifactPaths,
    year: int,
    predictions: pl.DataFrame,
) -> None:
    """Atomically persist licensed row predictions under local data only."""
    destination = paths.prediction(year)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".parquet.tmp")
    predictions.write_parquet(temporary, compression="zstd", statistics=True)
    temporary.replace(destination)


def write_state(paths: ArtifactPaths, state: AnnualState) -> None:
    """Persist an annual audit or failure record and completion stamp."""
    path = paths.state(state.year)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit = state.audit
    payload = {
        "schema_version": STATE_VERSION,
        "year": state.year,
        "status": state.status,
        "fingerprint": {
            "combined": state.fingerprint.combined,
            "input_files": dict(state.fingerprint.input_files),
            "code_files": dict(state.fingerprint.code_files),
            "specification": state.fingerprint.specification,
        },
        "causal_cutoff_audit": None
        if audit is None
        else {
            "evaluation_year": audit.evaluation_year,
            "train_start": audit.train_start.isoformat(),
            "train_cutoff": audit.train_cutoff.isoformat(),
            "train_max_target_month": audit.train_max_target_month.isoformat(),
            "training_years": audit.training_years,
            "training_rows": audit.training_rows,
            "evaluation_rows": audit.evaluation_rows,
            "evaluation_observed_rows": audit.evaluation_observed_rows,
        },
        "failure": state.failure,
    }
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    if audit is not None:
        pl.DataFrame({
            "evaluation_year": [audit.evaluation_year],
            "train_start": [audit.train_start],
            "train_cutoff": [audit.train_cutoff],
            "train_max_target_month": [audit.train_max_target_month],
            "training_years": [audit.training_years],
            "training_rows": [audit.training_rows],
            "evaluation_rows": [audit.evaluation_rows],
            "evaluation_observed_rows": [audit.evaluation_observed_rows],
        }).write_csv(paths.audit(state.year))
    if state.status in {"complete", "skipped"}:
        paths.stamp(state.year).write_text(
            state.fingerprint.combined + "\n",
            encoding="utf-8",
        )


def read_audit(paths: ArtifactPaths, year: int) -> CutoffAudit | None:
    """Read the typed one-row cutoff audit sidecar for a resumed fit."""
    path = paths.audit(year)
    if not path.is_file():
        return None
    frame = pl.read_csv(
        path,
        schema_overrides={
            "train_start": pl.Date,
            "train_cutoff": pl.Date,
            "train_max_target_month": pl.Date,
        },
    )
    if frame.height != 1:
        raise EquityRiskArtifactError(f"invalid annual audit sidecar: {path}")
    return CutoffAudit(
        evaluation_year=int(frame["evaluation_year"].item()),
        train_start=date.fromisoformat(str(frame["train_start"].item())),
        train_cutoff=date.fromisoformat(str(frame["train_cutoff"].item())),
        train_max_target_month=date.fromisoformat(
            str(frame["train_max_target_month"].item())
        ),
        training_years=int(frame["training_years"].item()),
        training_rows=int(frame["training_rows"].item()),
        evaluation_rows=int(frame["evaluation_rows"].item()),
        evaluation_observed_rows=int(
            frame["evaluation_observed_rows"].item()
        ),
    )
