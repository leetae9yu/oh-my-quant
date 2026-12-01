from calendar import monthrange
from datetime import date

import duckdb
import pytest

from scripts.collect_risk_equity_inputs import DAILY_RISK_SQL
from tests.test_risk_equity_panel import (
    Month, add_link, add_month, add_quarter, panel, setup_connection,
)


def test_sic_industry_is_truncated_not_rounded() -> None:
    # Given: the common fixture's SIC 3571 belongs to industry 35.
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31)))
    # When
    industry = panel(connection).project("sic2").fetchone()
    # Then
    assert industry == ("35",)


def test_next_month_uses_calendar_key_not_a_required_calendar_day_quote() -> None:
    # Given: April 2000 ended on Sunday; CRSP's actual last quote was Friday.
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 3, 31)))
    add_month(connection, Month(1, date(2000, 4, 28), ret=0.1))
    # When
    target = panel(connection).filter("signal_month = DATE '2000-03-31'").project(
        "target_return,target_observed"
    ).fetchone()
    # Then
    assert target == pytest.approx((0.1, True))


def test_already_delisted_signal_is_not_a_tradable_forecast_origin() -> None:
    # Given: monthly active/RW metadata can coexist with a known current exit.
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31), delist_flag="P"))
    # When / Then
    assert panel(connection).count("*").fetchone() == (0,)


def test_momentum_12_2_skips_only_the_latest_signal_month() -> None:
    # Given: January 1999 is outside, December inside, and January 2000 skipped.
    connection = setup_connection()
    for month in range(1, 13):
        value = -0.5 if month == 1 else 1.0 if month == 12 else 0.01
        add_month(connection, Month(1, date(1999, month, monthrange(1999, month)[1]), ret=value))
    add_month(connection, Month(1, date(2000, 1, 31), ret=0.5))
    # When
    momentum = panel(connection).project("behavior_momentum_12_2").fetchone()
    # Then: relative to February's target, February-December is months 12 through 2.
    assert momentum == pytest.approx((2 * 1.01**10 - 1,))


def test_announcement_age_measures_information_availability() -> None:
    # Given
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31)))
    add_link(connection, ("F", 1, date(1990, 1, 1), None))
    add_quarter(connection, ("F", date(1999, 12, 31), 1999, 4, date(2000, 1, 15), 1, 2, 100))
    # When
    age = panel(connection).project("fund_announcement_age_days").fetchone()
    # Then
    assert age == (16,)


def test_late_older_quarter_does_not_supersede_a_newer_available_quarter() -> None:
    # Given: conservative cumulative availability makes both known in May.
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 5, 31)))
    add_link(connection, ("F", 1, date(1990, 1, 1), None))
    add_quarter(connection, ("F", date(1999, 9, 30), 1999, 3, date(2000, 5, 20), 1, 2, 100))
    add_quarter(connection, ("F", date(1999, 12, 31), 1999, 4, date(2000, 2, 15), 1, 3, 110))
    # When
    quarter = panel(connection).project("fund_datadate").fetchone()
    # Then
    assert quarter == (date(1999, 12, 31),)


def test_ttm_dependencies_cannot_be_used_before_their_announcement() -> None:
    # Given: December's report date precedes a delayed September input.
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 3, 31)))
    add_link(connection, ("F", 1, date(1990, 1, 1), None))
    add_quarter(connection, ("F", date(1999, 9, 30), 1999, 3, date(2000, 5, 20), 1, 2, 100))
    add_quarter(connection, ("F", date(1999, 12, 31), 1999, 4, date(2000, 2, 15), 1, 3, 110))
    # When
    quarter = panel(connection).project("fund_datadate").fetchone()
    # Then: delay the combined feature record rather than expose unannounced inputs.
    assert quarter == (None,)


def test_asset_growth_does_not_turn_a_gapped_history_into_one_year() -> None:
    # Given: the fourth preceding row is fifteen months old.
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 5, 31)))
    add_link(connection, ("F", 1, date(1990, 1, 1), None))
    dates = ((1998, 12, 31), (1999, 6, 30), (1999, 9, 30), (1999, 12, 31), (2000, 3, 31))
    for i, parts in enumerate(dates):
        day = date(*parts)
        add_quarter(connection, ("F", day, day.year, (day.month - 1) // 3 + 1, day, 1, 2, 100 + i))
    # When
    growth = panel(connection).project("fund_asset_growth").fetchone()
    # Then
    assert growth == (None,)


def test_valid_delisting_return_is_an_observed_target() -> None:
    # Given: a company is tradable at signal, then exits with a measured return.
    connection = setup_connection()
    add_month(connection, Month(1, date(2000, 1, 31)))
    add_month(connection, Month(1, date(2000, 2, 29), ret=-0.2, delist_flag="G", trading="X"))
    # When
    target = panel(connection).project("target_return,target_second_moment,target_observed").fetchone()
    # Then
    assert target == pytest.approx((-0.2, 0.04, True))


def test_missing_volume_is_not_a_zero_trade_observation() -> None:
    # Given: one missing volume, one zero, and one observed positive volume.
    connection = duckdb.connect()
    connection.execute("""
        CREATE TABLE daily_fixture AS
        SELECT 1::BIGINT AS permno, DATE '2000-01-03' + i::INTEGER AS dlycaldt,
          0.1 AS dlyret, 10.0 AS dlyprc,
          CASE i WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE 100 END AS dlyvol,
          10.1 AS dlyask, 9.9 AS dlybid, 'EQTY' AS securitytype,
          'NS' AS sharetype, 'COM' AS securitysubtype, 'Y' AS usincflg,
          'CORP' AS issuertype, 'N' AS primaryexch, 'RW' AS conditionaltype,
          'A' AS tradingstatusflg FROM range(3) t(i)
    """)
    # When
    sql = DAILY_RISK_SQL.format(year=2000).replace("crsp.dsf_v2", "daily_fixture")
    sql = sql.replace("INTERVAL '1 month - 1 day'", "INTERVAL '1 month' - INTERVAL '1 day'")
    relation = connection.sql(sql)
    ratio = relation.project("liquidity_zero_volume_share").fetchone()
    # Then
    assert ratio == pytest.approx((0.5,))
