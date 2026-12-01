"""Current-vintage, announcement-lagged Compustat accounting SQL."""

from __future__ import annotations


def accounting_ctes(year: int) -> str:
    """Return quarterly-flow normalization and TTM accounting CTEs."""
    return f"""
    fundq_dedup AS (
        SELECT * EXCLUDE (dedup_rank)
        FROM (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY gvkey, datadate
                    ORDER BY (ibq IS NOT NULL) DESC, fyearq DESC, fqtr DESC
                ) AS dedup_rank
            FROM fundq_raw
            WHERE curcdq = 'USD'
              AND datadate BETWEEN DATE '{year - 4}-01-01' AND DATE '{year}-12-31'
        )
        WHERE dedup_rank = 1
    ),
    fundq_lagged AS (
        SELECT
            *,
            lag(fyearq) OVER firm_quarters AS previous_fyearq,
            lag(fqtr) OVER firm_quarters AS previous_fqtr,
            lag(oancfy) OVER firm_quarters AS previous_oancfy,
            lag(capxy) OVER firm_quarters AS previous_capxy,
            lag(dvy) OVER firm_quarters AS previous_dvy,
            lag(atq, 4) OVER firm_quarters AS atq_lag_4,
            lag(datadate, 4) OVER firm_quarters AS datadate_lag_4,
            lag(datadate, 3) OVER firm_quarters AS datadate_lag_3
        FROM fundq_dedup
        WINDOW firm_quarters AS (PARTITION BY gvkey ORDER BY datadate)
    ),
    fundq_quarters AS (
        SELECT
            *,
            greatest(
                datadate::DATE,
                coalesce(rdq::DATE, datadate::DATE + INTERVAL 90 DAY)
            )::DATE AS source_available_date,
            CASE
                WHEN fqtr = 1 THEN oancfy
                WHEN previous_fyearq = fyearq AND previous_fqtr = fqtr - 1
                THEN oancfy - previous_oancfy
            END AS oancf_quarter,
            CASE
                WHEN fqtr = 1 THEN capxy
                WHEN previous_fyearq = fyearq AND previous_fqtr = fqtr - 1
                THEN capxy - previous_capxy
            END AS capx_quarter,
            CASE
                WHEN fqtr = 1 THEN dvy
                WHEN previous_fyearq = fyearq AND previous_fqtr = fqtr - 1
                THEN dvy - previous_dvy
            END AS dividends_quarter
        FROM fundq_lagged
    ),
    accounting AS (
        SELECT
            gvkey,
            datadate::DATE AS datadate,
            rdq::DATE AS rdq,
            pdateq::DATE AS pdateq,
            fdateq::DATE AS fdateq,
            max(source_available_date) OVER (
                PARTITION BY gvkey ORDER BY datadate
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS available_date,
            (rdq IS NULL) AS announcement_fallback_90d,
            atq,
            ltq,
            cheq,
            CASE WHEN atq_lag_4 > 0
                      AND date_diff('month', datadate_lag_4, datadate) = 12
                 THEN atq / atq_lag_4 - 1.0 END AS asset_growth,
            CASE
                WHEN datadate_lag_3 = last_day(datadate - INTERVAL 9 MONTH)
                 AND count(ibq) OVER last_four = 4
                THEN sum(ibq) OVER last_four
            END AS ib_ttm,
            CASE
                WHEN datadate_lag_3 = last_day(datadate - INTERVAL 9 MONTH)
                 AND count(oancf_quarter) OVER last_four = 4
                THEN sum(oancf_quarter) OVER last_four
            END AS oancf_ttm
        FROM fundq_quarters
        WINDOW last_four AS (
            PARTITION BY gvkey ORDER BY datadate
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        )
    )
    """
