"""DuckDB SQL for the canonical E1-E3 equity-risk panel."""

from __future__ import annotations

from typing import Final

from omq.data.risk_equity_accounting_sql import accounting_ctes

FIRST_SIGNAL_YEAR: Final = 1990
LAST_SIGNAL_YEAR: Final = 2025


def panel_sql(year: int) -> str:
    """Return leakage-safe SQL for one signal year."""
    history_start = year - 4
    return f"""
    WITH monthly AS (
        SELECT
            m.permno::BIGINT AS permno,
            m.permco::BIGINT AS permco,
            m.date::DATE AS signal_date,
            last_day(m.date)::DATE AS signal_month,
            m.siccd,
            m.primaryexch,
            m.sharetype,
            m.securitysubtype,
            m.usincflg,
            m.issuertype,
            m.mthdelflg,
            m.mthprc::DOUBLE AS mthprc,
            m.mthcap::DOUBLE AS mthcap,
            m.mthret::DOUBLE AS mthret,
            s.signal_return_flag,
            s.signal_conditional_type,
            s.signal_trading_status
        FROM monthly_raw m
        LEFT JOIN monthly_status s
          ON s.permno = m.permno AND s.signal_month = m.date
        WHERE m.date BETWEEN DATE '{history_start}-01-01' AND DATE '{year + 1}-12-31'
    ),
    history AS (
        SELECT
            *,
            lag(signal_month, 11) OVER security_history AS month_lag_11,
            lag(signal_month, 35) OVER security_history AS month_lag_35,
            count(mthret) OVER (
                PARTITION BY permno ORDER BY signal_month
                ROWS BETWEEN 11 PRECEDING AND CURRENT ROW
            ) AS return_count_12,
            count(mthret) OVER (
                PARTITION BY permno ORDER BY signal_month
                ROWS BETWEEN 35 PRECEDING AND CURRENT ROW
            ) AS return_count_36,
            count(mthret) OVER (
                PARTITION BY permno ORDER BY signal_month
                ROWS BETWEEN 11 PRECEDING AND 1 PRECEDING
            ) AS momentum_count,
            stddev_pop(mthret) OVER (
                PARTITION BY permno ORDER BY signal_month
                ROWS BETWEEN 11 PRECEDING AND CURRENT ROW
            ) AS return_vol_12,
            avg(mthret * mthret) OVER (
                PARTITION BY permno ORDER BY signal_month
                ROWS BETWEEN 35 PRECEDING AND CURRENT ROW
            ) AS second_moment_36,
            exp(sum(ln(greatest(1.0 + mthret, 1e-12))) OVER (
                PARTITION BY permno ORDER BY signal_month
                ROWS BETWEEN 11 PRECEDING AND 1 PRECEDING
            )) - 1.0 AS momentum_12_2
        FROM monthly
        WINDOW security_history AS (PARTITION BY permno ORDER BY signal_month)
    ),
    signals AS (
        SELECT
            permno,
            permco,
            signal_month,
            signal_date,
            mthcap AS signal_cap,
            CASE WHEN siccd IS NULL THEN NULL
                 ELSE lpad(CAST(floor(siccd::BIGINT / 100)::BIGINT AS VARCHAR), 2, '0')
            END AS sic2,
            primaryexch AS exchange,
            mthret AS signal_return,
            signal_return_flag,
            signal_conditional_type,
            signal_trading_status,
            ln(mthcap) AS base_log_cap,
            ln(abs(mthprc)) AS base_log_price,
            CASE
                WHEN return_count_12 = 12
                 AND month_lag_11 = last_day(signal_month - INTERVAL 11 MONTH)
                THEN return_vol_12
            END AS base_return_vol_12m,
            CASE
                WHEN return_count_36 = 36
                 AND month_lag_35 = last_day(signal_month - INTERVAL 35 MONTH)
                THEN second_moment_36
            END AS base_second_moment_36m,
            CASE
                WHEN momentum_count = 11
                 AND month_lag_11 = last_day(signal_month - INTERVAL 11 MONTH)
                THEN momentum_12_2
            END AS behavior_momentum_12_2,
            mthret AS behavior_reversal_1m
        FROM history
        WHERE year(signal_month) = {year}
          AND sharetype = 'NS'
          AND securitysubtype = 'COM'
          AND usincflg = 'Y'
          AND issuertype IN ('ACOR', 'CORP')
          AND primaryexch IN ('N', 'A', 'Q')
          AND mthcap > 0
          AND mthdelflg = 'N'
          AND signal_conditional_type = 'RW'
          AND signal_trading_status = 'A'
    ),
    links AS (
        SELECT
            s.*,
            l.gvkey,
            row_number() OVER (
                PARTITION BY s.permno, s.signal_month
                ORDER BY CASE l.linkprim WHEN 'P' THEN 0 ELSE 10 END
                       + CASE l.linktype WHEN 'LC' THEN 0
                                         WHEN 'LU' THEN 1 ELSE 2 END,
                         l.linkdt DESC,
                         l.gvkey
            ) AS link_rank
        FROM signals s
        LEFT JOIN ccm_links l
          ON l.permno = s.permno
         AND l.linktype IN ('LC', 'LU', 'LS')
         AND l.linkprim IN ('P', 'C')
         AND l.linkdt <= s.signal_date
         AND (l.linkenddt IS NULL OR l.linkenddt >= s.signal_date)
    ),
    linked AS (
        SELECT * EXCLUDE (link_rank)
        FROM links
        WHERE link_rank = 1
    ),
    {accounting_ctes(year)},
    attached AS (
        SELECT
            l.*,
            q.datadate AS fund_datadate,
            q.available_date AS fund_available_date,
            date_diff('day', q.available_date, l.signal_date)
                AS fund_announcement_age_days,
            q.announcement_fallback_90d AS fund_announcement_fallback_90d,
            CASE WHEN q.datadate IS NULL THEN NULL ELSE true END
                AS fund_current_vintage,
            q.ib_ttm / nullif(q.atq, 0) AS fund_profitability,
            q.asset_growth AS fund_asset_growth,
            q.ltq / nullif(q.atq, 0) AS fund_leverage,
            q.cheq / nullif(q.atq, 0) AS fund_cash,
            (q.ib_ttm - q.oancf_ttm) / nullif(q.atq, 0) AS fund_accruals
        FROM linked l
        LEFT JOIN LATERAL (
            SELECT *
            FROM accounting a
            WHERE a.gvkey = l.gvkey
              AND a.available_date < l.signal_date
              AND date_diff('day', a.datadate, l.signal_date) BETWEEN 0 AND 548
            ORDER BY a.datadate DESC, a.available_date DESC
            LIMIT 1
        ) q ON true
    ),
    classes AS (
        SELECT
            *,
            CASE WHEN gvkey IS NULL THEN NULL ELSE
                count(*) OVER (PARTITION BY gvkey, signal_month) > 1
            END AS fund_duplicate_share_class
        FROM attached
    ),
    industry AS (
        SELECT
            *,
            behavior_momentum_12_2
              - avg(behavior_momentum_12_2) OVER (PARTITION BY signal_month, sic2)
                AS behavior_industry_relative_momentum,
            behavior_reversal_1m
              - avg(behavior_reversal_1m) OVER (PARTITION BY signal_month, sic2)
                AS behavior_industry_relative_reversal
        FROM classes
    )
    SELECT
        i.permno,
        i.signal_month,
        i.signal_date,
        last_day(i.signal_month + INTERVAL 1 MONTH)::DATE AS target_month,
        t.mthret AS target_return,
        t.mthret * t.mthret AS target_second_moment,
        (t.mthret IS NOT NULL) AS target_observed,
        t.signal_return_flag AS target_return_flag,
        t.mthdelflg AS target_delist_flag,
        i.signal_cap,
        i.sic2,
        i.exchange,
        i.gvkey,
        i.signal_return,
        i.signal_return_flag,
        i.signal_conditional_type,
        i.signal_trading_status,
        i.fund_duplicate_share_class,
        i.base_log_cap,
        i.base_log_price,
        i.base_return_vol_12m,
        i.base_second_moment_36m,
        i.behavior_momentum_12_2,
        i.behavior_reversal_1m,
        i.behavior_industry_relative_momentum,
        i.behavior_industry_relative_reversal,
        i.fund_profitability,
        i.fund_asset_growth,
        i.fund_leverage,
        i.fund_cash,
        i.fund_accruals,
        i.fund_datadate,
        i.fund_available_date,
        i.fund_announcement_age_days,
        i.fund_announcement_fallback_90d,
        i.fund_current_vintage,
        d.liquidity_downside_second_moment,
        d.liquidity_downside_third_abs_moment,
        d.liquidity_downside_fourth_moment,
        d.liquidity_max_daily_return,
        d.liquidity_mean_abs_return,
        d.liquidity_mean_dollar_volume,
        d.liquidity_zero_volume_share,
        d.liquidity_mean_volume,
        d.liquidity_mean_abs_price,
        d.liquidity_mean_relative_spread,
        d.liquidity_daily_observations
    FROM industry i
    LEFT JOIN monthly t
      ON t.permno = i.permno
     AND t.signal_month = last_day(i.signal_month + INTERVAL 1 MONTH)
    LEFT JOIN daily_risk d
      ON d.permno = i.permno
     AND d.signal_month = i.signal_month
    ORDER BY i.signal_month, i.permno
    """
