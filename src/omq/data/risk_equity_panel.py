"""Canonical E1-E3 equity-risk panel contract and DuckDB execution helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

import duckdb

from omq.data.risk_equity_sql import panel_sql

BASE_FEATURES: Final[tuple[str, ...]] = (
    "base_log_cap",
    "base_log_price",
    "base_return_vol_12m",
    "base_second_moment_36m",
)
BEHAVIOR_FEATURES: Final[tuple[str, ...]] = (
    "behavior_momentum_12_2",
    "behavior_reversal_1m",
    "behavior_industry_relative_momentum",
    "behavior_industry_relative_reversal",
)
FUND_FEATURES: Final[tuple[str, ...]] = (
    "fund_profitability",
    "fund_asset_growth",
    "fund_leverage",
    "fund_cash",
    "fund_accruals",
    "fund_announcement_age_days",
    "fund_announcement_fallback_90d",
    "fund_current_vintage",
)
LIQUIDITY_FEATURES: Final[tuple[str, ...]] = (
    "liquidity_downside_second_moment",
    "liquidity_downside_third_abs_moment",
    "liquidity_downside_fourth_moment",
    "liquidity_max_daily_return",
    "liquidity_mean_abs_return",
    "liquidity_mean_dollar_volume",
    "liquidity_zero_volume_share",
    "liquidity_mean_volume",
    "liquidity_mean_abs_price",
    "liquidity_mean_relative_spread",
    "liquidity_daily_observations",
)
KEY_COLUMNS: Final[tuple[str, ...]] = (
    "permno",
    "signal_month",
    "signal_date",
    "target_month",
    "signal_cap",
    "sic2",
    "exchange",
    "gvkey",
)
LABEL_COLUMNS: Final[tuple[str, ...]] = (
    "target_return",
    "target_second_moment",
    "target_observed",
    "target_return_flag",
    "target_delist_flag",
)


class FeatureGroups(TypedDict):
    """Machine-readable feature group names."""

    base: list[str]
    behavior: list[str]
    fund: list[str]
    liquidity: list[str]


class ManifestPayload(TypedDict):
    """Serialized panel API contract consumed by model runners."""

    schema_version: str
    keys: list[str]
    labels: list[str]
    target_column: str
    return_column: str
    metadata_categoricals: list[str]
    target_expression: str
    cohort_rule: str
    missing_value_policy: str
    feature_groups: FeatureGroups
    source_vintage: str
    strict_point_in_time: bool


@dataclass(frozen=True, slots=True)
class PanelSources:
    """Paths used to register the licensed raw inputs in DuckDB."""

    monthly_glob: Path
    monthly_status_glob: Path
    daily_risk_glob: Path
    fundq_glob: Path
    links_file: Path


def feature_manifest() -> ManifestPayload:
    """Return the stable feature-group and target contract."""
    return {
        "schema_version": "risk_equity_panel_v2",
        "keys": list(KEY_COLUMNS),
        "labels": list(LABEL_COLUMNS),
        "target_column": "target_second_moment",
        "return_column": "target_return",
        "metadata_categoricals": ["sic2", "exchange"],
        "target_expression": "target_return ** 2",
        "cohort_rule": (
            "signal-month NS/EQTY/COM, US-incorporated ACOR/CORP, N/A/Q exchange, "
            "positive lagged market cap, conditionaltype RW, tradingstatusflg A, "
            "signal-month mthdelflg N; calendar month keys with actual signal-date availability"
        ),
        "missing_value_policy": (
            "Keep native feature missing values; exclude missing labels only at fit/score time"
        ),
        "feature_groups": {
            "base": list(BASE_FEATURES),
            "behavior": list(BEHAVIOR_FEATURES),
            "fund": list(FUND_FEATURES),
            "liquidity": list(LIQUIDITY_FEATURES),
        },
        "source_vintage": "Compustat current vintage with announcement-delay handling",
        "strict_point_in_time": False,
    }


def write_feature_manifest(path: Path) -> None:
    """Write the runner-facing JSON feature contract."""
    path.write_text(
        json.dumps(feature_manifest(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def configure_duckdb(connection: duckdb.DuckDBPyConnection, temp_dir: Path) -> None:
    """Apply the shared-machine resource contract."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    connection.execute("SET threads = 1")
    connection.execute("SET memory_limit = '1GiB'")
    connection.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")
    connection.execute("SET preserve_insertion_order = false")


def register_sources(
    connection: duckdb.DuckDBPyConnection,
    sources: PanelSources,
) -> None:
    """Register projection-pushed Parquet views without materializing full panels."""
    connection.execute(
        f"""
        CREATE OR REPLACE VIEW monthly_raw AS
        SELECT * FROM read_parquet('{sources.monthly_glob.as_posix()}',
                                   union_by_name=true)
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE VIEW monthly_status AS
        SELECT * FROM read_parquet('{sources.monthly_status_glob.as_posix()}',
                                   union_by_name=true)
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE VIEW daily_risk AS
        SELECT * FROM read_parquet('{sources.daily_risk_glob.as_posix()}',
                                   union_by_name=true)
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE VIEW fundq_raw AS
        SELECT * FROM read_parquet('{sources.fundq_glob.as_posix()}',
                                   union_by_name=true)
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE VIEW ccm_links AS
        SELECT * FROM read_parquet('{sources.links_file.as_posix()}')
        """
    )


def build_panel_year(
    connection: duckdb.DuckDBPyConnection,
    year: int,
    output_path: Path,
) -> None:
    """Build one signal year so memory stays bounded and reruns remain cacheable."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sql = panel_sql(year)
    connection.execute(
        f"""
        COPY ({sql})
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """
    )
