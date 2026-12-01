import numpy as np
import pandas as pd
import pytest

from omq.data.valuation import (
    aggregate_valuation,
    firm_market_caps,
    firm_valuation_panel,
    index_valuation,
    members_at,
    quarterly_fundamentals,
)


def _fundq(rows: list[dict[str, object]]) -> pd.DataFrame:
    base = {"curcdq": "USD", "fyearq": 2020, "ibq": 1.0, "saleq": 10.0, "oibdpq": 2.0,
            "ceqq": 50.0, "rdq": pd.NaT}
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["datadate"] = pd.to_datetime(df["datadate"])
    df["rdq"] = pd.to_datetime(df["rdq"])
    return df


def test_ttm_requires_four_consecutive_quarters() -> None:
    # Given: quarters Mar/Jun/Sep/Dec 2020, then a missing Mar 2021 and Jun 2021.
    q = quarterly_fundamentals(_fundq([
        {"gvkey": "1", "datadate": d, "ibq": v}
        for d, v in [("2020-03-31", 1), ("2020-06-30", 2), ("2020-09-30", 3),
                     ("2020-12-31", 4), ("2021-06-30", 5)]
    ]))
    # Then: TTM exists only when the last four quarters are contiguous.
    assert q["ib_ttm"].tolist()[3] == 10
    assert np.isnan(q["ib_ttm"].tolist()[4])
    assert q["ib_ttm"].isna().sum() == 4


def test_fiscal_year_change_duplicate_keeps_row_with_earnings() -> None:
    q = quarterly_fundamentals(_fundq([
        {"gvkey": "1", "datadate": "2020-03-31", "fyearq": 2019, "ibq": 3.0},
        {"gvkey": "1", "datadate": "2020-03-31", "fyearq": 2020, "ibq": None},
    ]))
    assert len(q) == 1
    assert q["datadate"].tolist() == [pd.Timestamp("2020-03-31")]


def test_availability_uses_rdq_else_fallback_lag_and_never_goes_backwards() -> None:
    q = quarterly_fundamentals(_fundq([
        {"gvkey": "1", "datadate": "2020-03-31", "rdq": "2020-08-15"},
        {"gvkey": "1", "datadate": "2020-06-30", "rdq": "2020-07-20"},
        {"gvkey": "1", "datadate": "2020-09-30"},
    ]))
    assert q["available"].tolist() == [
        pd.Timestamp("2020-08-15"), pd.Timestamp("2020-08-15"), pd.Timestamp("2020-12-29")]
    assert q["rdq_imputed"].tolist() == [False, False, True]


def test_non_usd_quarters_are_dropped() -> None:
    q = quarterly_fundamentals(_fundq([
        {"gvkey": "1", "datadate": "2020-03-31", "curcdq": "CAD"},
    ]))
    assert q.empty


def _msf(rows: list[dict[str, object]]) -> pd.DataFrame:
    base = {"sharetype": "NS", "securitysubtype": "COM", "primaryexch": "Q", "usincflg": "Y"}
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["date"] = pd.to_datetime(df["date"])
    return df


def _links(rows: list[dict[str, object]]) -> pd.DataFrame:
    base = {"linkprim": "P", "linktype": "LC", "linkenddt": pd.NaT}
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["linkdt"] = pd.to_datetime(df["linkdt"])
    df["linkenddt"] = pd.to_datetime(df["linkenddt"])
    return df


def test_market_cap_sums_share_classes_and_respects_link_dates() -> None:
    msf = _msf([
        {"permno": 1, "date": "2020-01-31", "mthcap": 1000.0},
        {"permno": 2, "date": "2020-01-31", "mthcap": 500.0},
        {"permno": 3, "date": "2020-01-31", "mthcap": 700.0, "sharetype": "AD"},
        {"permno": 4, "date": "2020-01-31", "mthcap": 900.0},
    ])
    links = _links([
        {"permno": 1, "gvkey": "A", "linkdt": "2010-01-01"},
        {"permno": 2, "gvkey": "A", "linkdt": "2010-01-01", "linkprim": "C"},
        {"permno": 3, "gvkey": "B", "linkdt": "2010-01-01"},
        {"permno": 4, "gvkey": "C", "linkdt": "2021-01-01"},
    ])
    caps = firm_market_caps(msf, links)
    assert caps["gvkey"].tolist() == ["A"]
    assert caps["mktcap"].tolist() == [1.5]
    assert caps["n_classes"].tolist() == [2]


def test_panel_only_sees_quarters_announced_by_month_end() -> None:
    caps = pd.DataFrame({"gvkey": ["A", "A"], "mktcap": [100.0, 100.0],
                         "date": pd.to_datetime(["2020-04-30", "2020-05-29"])})
    quarters = pd.DataFrame({
        "gvkey": ["A"], "datadate": pd.to_datetime(["2020-03-31"]),
        "available": pd.to_datetime(["2020-05-10"]), "rdq_imputed": [False],
        "ib_ttm": [5.0], "sale_ttm": [50.0], "oibdp_ttm": [8.0], "ceq": [40.0],
    })
    panel = firm_valuation_panel(caps, quarters)
    assert np.isnan(panel["ib_ttm"].tolist()[0])
    assert panel["ib_ttm"].tolist()[1] == 5.0


def test_panel_drops_stale_fundamentals() -> None:
    caps = pd.DataFrame({"gvkey": ["A"], "mktcap": [100.0], "date": pd.to_datetime(["2022-06-30"])})
    quarters = pd.DataFrame({
        "gvkey": ["A"], "datadate": pd.to_datetime(["2020-09-30"]),
        "available": pd.to_datetime(["2020-11-01"]), "rdq_imputed": [False],
        "ib_ttm": [5.0], "sale_ttm": [50.0], "oibdp_ttm": [8.0], "ceq": [40.0],
    })
    assert firm_valuation_panel(caps, quarters)["ib_ttm"].isna().all()


def test_members_at_uses_open_ended_spells() -> None:
    panel = pd.DataFrame({"gvkey": ["A", "A", "B"],
                          "date": pd.to_datetime(["2019-12-31", "2020-02-29", "2020-02-29"])})
    members = pd.DataFrame({"gvkey": ["A"], "start": pd.to_datetime(["2020-01-01"]), "thru": [pd.NaT]})
    assert members_at(panel, members).tolist() == [False, True, False]


def test_aggregate_is_ratio_of_sums_including_losses() -> None:
    panel = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-31"] * 3), "gvkey": ["A", "B", "C"],
        "mktcap": [100.0, 100.0, 200.0],
        "ib_ttm": [10.0, -4.0, np.nan], "ceq": [50.0, 50.0, 100.0],
        "sale_ttm": [80.0, 20.0, 100.0], "oibdp_ttm": [20.0, 0.0, 30.0],
    })
    row = aggregate_valuation(panel, "test").iloc[0]
    assert row["ep"] == pytest.approx(6.0 / 200.0)
    assert row["ep_coverage"] == pytest.approx(0.5)
    assert row["bm"] == pytest.approx(0.5)
    assert row["n_firms"] == 3


def test_index_valuation_lags_eps_and_cpi() -> None:
    months = pd.period_range("2000-01", "2011-12", freq="M")
    index = pd.DataFrame({"date": months.to_timestamp(how="end").normalize(),
                          "prccm": 100.0, "epsx12": np.arange(len(months), dtype=float) + 1,
                          "dvpsxm": 2.0})
    cpi = pd.DataFrame({"date": months.to_timestamp(), "cpi": 100.0})
    out = index_valuation(index, cpi, eps_lag_months=3)
    assert np.isnan(out["ep"].tolist()[2])
    assert out["ep"].tolist()[3] == pytest.approx(1 / 100)
    assert out["dy"].tolist()[3] == pytest.approx(0.02)
    cape = out["cape"].tolist()
    first_cape = next(i for i, v in enumerate(cape) if not np.isnan(v))
    assert first_cape == 122
    assert cape[first_cape] == pytest.approx(100 / np.mean(np.arange(120) + 1))
