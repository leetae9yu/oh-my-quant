"""Frozen feature, model, and annual-split contracts for E1-E3."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Final, assert_never, override

from omq.data.risk_equity_panel import ManifestPayload, feature_manifest

FIRST_EVALUATION_YEAR: Final = 2000
LAST_EVALUATION_YEAR: Final = 2025
LOOKBACK_YEARS: Final = 10
MINIMUM_TRAIN_YEARS: Final = 5
PREDICTION_FLOOR: Final = 1e-12
PORTFOLIO_COST_RATE: Final = 0.001
TAIL_THRESHOLD: Final = -0.10
MODEL_SEED: Final = 20261004


class FeatureSet(StrEnum):
    """Frozen price baseline and the three preregistered additions."""

    BASE = "base"
    BEHAVIOR = "behavior"
    FUND = "fund"
    LIQUIDITY = "liquidity"


class ModelFamily(StrEnum):
    """Preregistered model families."""

    HGB = "hgb_poisson"
    LINEAR = "linear_poisson"
    HISTORICAL = "historical_36m"


@dataclass(frozen=True, slots=True)
class AnnualWindow:
    """Strictly matured training and evaluation target-month bounds."""

    evaluation_year: int
    train_start: date
    train_cutoff: date
    evaluation_end: date

    @classmethod
    def for_year(cls, year: int) -> AnnualWindow:
        """Create the frozen ten-year target-month window."""
        if not FIRST_EVALUATION_YEAR <= year <= LAST_EVALUATION_YEAR:
            raise EquityRiskContractError(
                "evaluation year must be "
                f"{FIRST_EVALUATION_YEAR}..{LAST_EVALUATION_YEAR}, got {year}"
            )
        return cls(
            evaluation_year=year,
            train_start=date(year - LOOKBACK_YEARS, 1, 1),
            train_cutoff=date(year, 1, 1),
            evaluation_end=date(year + 1, 1, 1),
        )


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One frozen model and feature-set combination."""

    family: ModelFamily
    feature_set: FeatureSet
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...] = ("sic2", "exchange")

    @property
    def prediction_column(self) -> str:
        """Return the stable wide prediction column name."""
        return f"pred_{self.family.value}_{self.feature_set.value}"


@dataclass(frozen=True, slots=True)
class PredictionSpec:
    """Stable identity of one prediction column."""

    family: ModelFamily
    feature_set: FeatureSet
    column: str


@dataclass(frozen=True, slots=True)
class EquityRiskContractError(ValueError):
    """Raised when the immutable E1-E3 contract is violated."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def frozen_manifest() -> ManifestPayload:
    """Read and validate the canonical feature manifest source."""
    manifest = feature_manifest()
    if manifest["target_column"] != "target_second_moment":
        raise EquityRiskContractError("primary target must be target_second_moment")
    if manifest["metadata_categoricals"] != ["sic2", "exchange"]:
        raise EquityRiskContractError("categorical contract must be sic2 and exchange")
    return manifest


def feature_columns(feature_set: FeatureSet) -> tuple[str, ...]:
    """Return base features plus exactly one registered treatment group."""
    groups = frozen_manifest()["feature_groups"]
    base = tuple(groups["base"])
    match feature_set:
        case FeatureSet.BASE:
            return base
        case FeatureSet.BEHAVIOR:
            return (*base, *groups["behavior"])
        case FeatureSet.FUND:
            return (*base, *groups["fund"])
        case FeatureSet.LIQUIDITY:
            return (*base, *groups["liquidity"])
        case unreachable:
            assert_never(unreachable)


def model_specs() -> tuple[ModelSpec, ...]:
    """Return all eight fitted models in stable output order."""
    return tuple(
        ModelSpec(family, feature_set, feature_columns(feature_set))
        for family in (ModelFamily.HGB, ModelFamily.LINEAR)
        for feature_set in FeatureSet
    )


def prediction_specs() -> tuple[PredictionSpec, ...]:
    """Return eight fitted predictions and the historical comparison."""
    fitted = tuple(
        PredictionSpec(spec.family, spec.feature_set, spec.prediction_column)
        for spec in model_specs()
    )
    return (
        *fitted,
        PredictionSpec(
            ModelFamily.HISTORICAL,
            FeatureSet.BASE,
            "pred_historical_36m",
        ),
    )


def required_panel_columns() -> tuple[str, ...]:
    """Return the exact panel projection required by fitting and diagnostics."""
    manifest = frozen_manifest()
    groups = manifest["feature_groups"]
    features = tuple(
        column
        for group in (
            groups["base"],
            groups["behavior"],
            groups["fund"],
            groups["liquidity"],
        )
        for column in group
    )
    return (
        *manifest["keys"],
        *manifest["labels"],
        "fund_duplicate_share_class",
        *features,
    )
