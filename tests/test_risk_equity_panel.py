"""Leakage, universe, accounting, and label contracts for the E1-E3 panel."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import pytest

from omq.data.risk_equity_sql import panel_sql


@dataclass(frozen=True, slots=True)
class Month:
    """Minimal CRSP monthly fixture plus separately collected status."""

    permno: int
    month: date
    ret: float | None = 0.01
    conditional: str = "RW"
    trading: str = "A"
    return_flag: str = "CR"
    delist_flag: str | None = "N"
    cap: float = 100.0
    sharetype: str = "NS"


def setup_connection() -> duckdb.DuckDBPyConnection:
    """Create source-shaped in-memory tables used by the production SQL."""
    connection = duckdb.connect()
    connection.execute("""
        CREATE TABLE monthly_raw (
            permno BIGINT, permco BIGINT, date DATE, siccd BIGINT,
            primaryexch VARCHAR, sharetype VARCHAR, securitysubtype VARCHAR,
            usincflg VARCHAR, issuertype VARCHAR, mthdelflg VARCHAR,
            mthprc DOUBLE, mthcap DOUBLE, mthret DOUBLE
        );
        CREATE TABLE monthly_status (
            permno BIGINT, signal_month DATE, signal_return_flag VARCHAR,
            signal_conditional_type VARCHAR, signal_trading_status VARCHAR
        );
        CREATE TABLE ccm_links (
            gvkey VARCHAR, permno BIGINT, linktype VARCHAR, linkprim VARCHAR,
            linkdt DATE, linkenddt DATE
        );
        CREATE TABLE fundq_raw (
            gvkey VARCHAR, datadate DATE, fyearq BIGINT, fqtr BIGINT,
            rdq DATE, pdateq DATE, fdateq DATE, curcdq VARCHAR,
            ibq DOUBLE, oancfy DOUBLE, capxy DOUBLE, dvy DOUBLE,
            atq DOUBLE, ltq DOUBLE, cheq DOUBLE
        );
        CREATE TABLE daily_risk (
            permno BIGINT, signal_month DATE,
            liquidity_downside_second_moment DOUBLE,
            liquidity_downside_third_abs_moment DOUBLE,
            liquidity_downside_fourth_moment DOUBLE,
            liquidity_max_daily_return DOUBLE,
            liquidity_mean_abs_return DOUBLE,
            liquidity_mean_dollar_volume DOUBLE,
            liquidity_zero_volume_share DOUBLE,
            liquidity_mean_volume DOUBLE,
            liquidity_mean_abs_price DOUBLE,
            liquidity_mean_relative_spread DOUBLE,
            liquidity_daily_observations BIGINT
        )
    """)
    return connection


def add_month(connection: duckdb.DuckDBPyConnection, row: Month) -> None:
    """Insert one monthly observation and its separately sourced status flags."""
    connection.execute(
        "INSERT INTO monthly_raw VALUES (?, 10, ?, 3571, 'N', ?, 'COM', "
        "'Y', 'CORP', ?, 10.0, ?, ?)",
        [row.permno, row.month, row.sharetype, row.delist_flag, row.cap, row.ret],
    )
    connection.execute(
        "INSERT INTO monthly_status VALUES (?, ?, ?, ?, ?)",
        [
            row.permno,
            row.month,
            row.return_flag,
            row.conditional,
            row.trading,
        ],
    )


def add_link(
    connection: duckdb.DuckDBPyConnection,
    values: tuple[str, int, date, date | None],
) -> None:
    """Insert one preferred LC interval."""
    gvkey, permno, start, end = values
    connection.execute(
        "INSERT INTO ccm_links VALUES (?, ?, 'LC', 'P', ?, ?)",
        [gvkey, permno, start, end],
    )


def add_quarter(
    connection: duckdb.DuckDBPyConnection,
    values: tuple[str, date, int, int, date | None, float, float, float],
) -> None:
    """Insert one current-vintage quarterly record."""
    gvkey, datadate, fyear, quarter, rdq, ibq, oancfy, assets = values
    connection.execute(
        "INSERT INTO fundq_raw VALUES (?, ?, ?, ?, ?, NULL, NULL, 'USD', "
        "?, ?, 0.0, 0.0, ?, 40.0, 10.0)",
        [gvkey, datadate, fyear, quarter, rdq, ibq, oancfy, assets],
    )


def panel(connection: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyRelation:
    """Execute the production query for the fixture year."""
    return connection.sql(panel_sql(2000))


def test_left_join_keeps_missing_labels_and_preserves_flags() -> None:
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31)))
    add_month(
        connection,
        Month(
            1,
            date(2000, 2, 29),
            ret=None,
            conditional="NT",
            trading="X",
            return_flag="MP",
            delist_flag="G",
        ),
    )

    row = panel(connection).fetchone()

    assert row is not None
    columns = [item[0] for item in panel(connection).description]
    result = dict(zip(columns, row, strict=True))
    assert result["target_return"] is None
    assert result["target_second_moment"] is None
    assert result["target_observed"] is False
    assert result["target_return_flag"] == "MP"
    assert result["target_delist_flag"] == "G"


def test_active_as_of_universe_uses_only_signal_month_status() -> None:
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31)))
    add_month(connection, Month(2, date(2000, 1, 31), conditional="NT", trading="X"))
    add_month(connection, Month(3, date(2000, 1, 31), sharetype="ADR"))

    permnos = {row[0] for row in panel(connection).project("permno").fetchall()}

    assert permnos == {1}


def test_announcement_date_must_be_strictly_before_signal() -> None:
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31)))
    add_link(connection, ("OLD", 1, date(1990, 1, 1), None))
    add_quarter(
        connection,
        ("OLD", date(1999, 9, 30), 1999, 3, None, 2.0, 6.0, 100.0),
    )
    add_quarter(
        connection,
        ("OLD", date(1999, 12, 31), 1999, 4, date(2000, 1, 31), 9.0, 10.0, 100.0),
    )

    row = panel(connection).project(
        "fund_datadate, fund_announcement_fallback_90d"
    ).fetchone()

    assert row == (date(1999, 9, 30), True)


def test_ytd_flow_resets_before_ttm_accruals() -> None:
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 5, 31)))
    add_link(connection, ("FLOW", 1, date(1990, 1, 1), None))
    quarters = (
        ("FLOW", date(1999, 3, 31), 1999, 1, date(1999, 4, 15), 2.0, 1.0, 100.0),
        ("FLOW", date(1999, 6, 30), 1999, 2, date(1999, 7, 15), 2.0, 3.0, 100.0),
        ("FLOW", date(1999, 9, 30), 1999, 3, date(1999, 10, 15), 2.0, 6.0, 100.0),
        ("FLOW", date(1999, 12, 31), 1999, 4, date(2000, 1, 15), 2.0, 10.0, 100.0),
        ("FLOW", date(2000, 3, 31), 2000, 1, date(2000, 4, 15), 2.0, 5.0, 100.0),
    )
    for quarter in quarters:
        add_quarter(connection, quarter)

    row = panel(connection).project("fund_profitability, fund_accruals").fetchone()

    assert row == pytest.approx((0.08, -0.06))


def test_ccm_links_respect_effective_intervals() -> None:
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31)))
    add_link(connection, ("OLD", 1, date(1990, 1, 1), date(1999, 12, 31)))
    add_link(connection, ("NEW", 1, date(2000, 1, 1), None))

    assert panel(connection).project("gvkey").fetchone() == ("NEW",)


def test_duplicate_share_classes_are_marked_not_dropped() -> None:
    connection = setup_connection()
    for permno in (1, 2):
        add_month(connection, Month(permno, date(2000, 1, 31)))
        add_link(connection, ("SAME", permno, date(1990, 1, 1), None))

    rows = panel(connection).project(
        "permno, fund_duplicate_share_class"
    ).order("permno").fetchall()

    assert rows == [(1, True), (2, True)]


def test_future_inputs_cannot_change_current_features_or_membership() -> None:
    connection = setup_connection()
    for month in range(1, 13):
        add_month(connection, Month(1, date(1999, month, 28), ret=0.01))
    add_month(connection, Month(1, date(2000, 1, 31), ret=-0.02))
    columns = (
        "permno, signal_month, base_return_vol_12m, "
        "behavior_momentum_12_2, behavior_reversal_1m"
    )
    before = panel(connection).project(columns).fetchall()
    add_month(connection, Month(1, date(2001, 1, 31), ret=100.0))
    add_month(connection, Month(2, date(2001, 1, 31), ret=100.0))

    after = panel(connection).project(columns).fetchall()

    assert after == before
