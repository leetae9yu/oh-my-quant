"""Point-in-time valuation panels from CRSP monthly equities and Compustat quarterly data.

Availability rule: a fiscal quarter is usable from its earnings announcement date (rdq);
without rdq it is assumed usable FALLBACK_LAG_DAYS after the quarter end. Compustat values
are the current vintage (restatements possible), so this removes announcement look-ahead
only, not restatement look-ahead. Units: USD millions.
"""
import numpy as np
import pandas as pd

FALLBACK_LAG_DAYS = 90
MAX_QUARTER_AGE_DAYS = 548
CRSP_CAP_THOUSANDS_PER_MILLION = 1000.0
FLOW_ITEMS = {"ibq": "ib_ttm", "saleq": "sale_ttm", "oibdpq": "oibdp_ttm"}
LINKTYPE_RANK = {"LC": 0, "LU": 1, "LS": 2}


def quarterly_fundamentals(fundq: pd.DataFrame) -> pd.DataFrame:
    """USD quarters with trailing-12-month flows, stock items and an availability date.

    Fiscal-year-end changes duplicate a (gvkey, datadate); keep the row with earnings,
    then the newer fiscal calendar. TTM sums need four consecutive calendar quarters.
    """
    q = fundq.loc[fundq["curcdq"] == "USD"].copy()
    q["has_ib"] = q["ibq"].notna()
    q = (q.sort_values(["gvkey", "datadate", "has_ib", "fyearq"], ascending=[True, True, False, False])
          .drop_duplicates(["gvkey", "datadate"]))
    q = q.sort_values(["gvkey", "datadate"]).reset_index(drop=True)

    month = q["datadate"].dt.year * 12 + q["datadate"].dt.month
    same_firm = q["gvkey"].eq(q["gvkey"].shift(3))
    consecutive = same_firm & (month - month.groupby(q["gvkey"]).shift(3)).eq(9)
    for item, ttm in FLOW_ITEMS.items():
        summed = q.groupby("gvkey")[item].rolling(4, min_periods=4).sum().reset_index(level=0, drop=True)
        q[ttm] = summed.where(consecutive)

    q["rdq_imputed"] = q["rdq"].isna()
    q["available"] = q["rdq"].fillna(q["datadate"] + pd.Timedelta(days=FALLBACK_LAG_DAYS))
    q["available"] = q[["available", "datadate"]].max(axis=1)
    # A later quarter can be announced before a restated earlier one; availability must not
    # make an older quarter supersede a newer one, so use the running max per firm.
    q["available"] = q.groupby("gvkey")["available"].cummax()
    q = q.rename(columns={"ceqq": "ceq"})
    return q[["gvkey", "datadate", "available", "rdq_imputed", *FLOW_ITEMS.values(), "ceq"]]


def firm_market_caps(msf: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Firm (gvkey) month-end market cap summed over all linked common share classes.

    Keeps NYSE/AMEX/Nasdaq ordinary common shares (no ADRs, units, SBIs). Each permno-month
    maps to one gvkey: primary links first, then LC > LU > LS.
    """
    eq = msf.loc[
        (msf["sharetype"] == "NS") & (msf["securitysubtype"] == "COM")
        & msf["primaryexch"].isin(["N", "A", "Q"]) & (msf["mthcap"] > 0),
        ["permno", "date", "mthcap", "primaryexch", "usincflg"],
    ]
    lk = links.dropna(subset=["permno"]).assign(
        permno=lambda d: d["permno"].astype("int64"),
        linkenddt=lambda d: d["linkenddt"].fillna(pd.Timestamp("2262-01-01")),
        rank=lambda d: (d["linkprim"] != "P").astype(int) * 10 + d["linktype"].map(LINKTYPE_RANK),
    )
    j = eq.merge(lk[["permno", "gvkey", "linkdt", "linkenddt", "rank"]], on="permno")
    j = j.loc[(j["date"] >= j["linkdt"]) & (j["date"] <= j["linkenddt"])]
    j = j.sort_values(["permno", "date", "rank"]).drop_duplicates(["permno", "date"])
    j["mktcap"] = j["mthcap"] / CRSP_CAP_THOUSANDS_PER_MILLION
    j["nasdaq"] = j["primaryexch"] == "Q"
    j["us_inc"] = j["usincflg"] == "Y"
    return (j.groupby(["gvkey", "date"], as_index=False)
             .agg(mktcap=("mktcap", "sum"), n_classes=("permno", "size"),
                  nasdaq=("nasdaq", "max"), us_inc=("us_inc", "max")))


def firm_valuation_panel(caps: pd.DataFrame, quarters: pd.DataFrame) -> pd.DataFrame:
    """Attach, for each firm month-end, the latest quarter already available at that date."""
    left = caps.sort_values("date")
    right = quarters.sort_values("available")
    panel = pd.merge_asof(left, right, left_on="date", right_on="available", by="gvkey",
                          direction="backward", allow_exact_matches=True)
    stale = (panel["date"] - panel["datadate"]).dt.days > MAX_QUARTER_AGE_DAYS
    fundamentals = ["datadate", "available", "rdq_imputed", *FLOW_ITEMS.values(), "ceq"]
    panel["rdq_imputed"] = panel["rdq_imputed"].astype("boolean")
    for col in fundamentals:
        panel[col] = panel[col].mask(stale)
    return panel.sort_values(["gvkey", "date"]).reset_index(drop=True)


def members_at(panel: pd.DataFrame, members: pd.DataFrame) -> pd.Series:
    """Boolean mask: firm is an index constituent at the panel month-end."""
    spells = members.assign(thru=members["thru"].fillna(pd.Timestamp("2262-01-01")))
    hit = panel[["gvkey", "date"]].reset_index().merge(spells[["gvkey", "start", "thru"]], on="gvkey")
    hit = hit.loc[(hit["date"] >= hit["start"]) & (hit["date"] <= hit["thru"]), "index"]
    return pd.Series(panel.index.isin(hit.unique()), index=panel.index)


def aggregate_valuation(panel: pd.DataFrame, universe: str) -> pd.DataFrame:
    """Cap-weighted aggregate yields: sum(fundamental) / sum(market cap) over covered firms.

    Loss-making firms are kept (negative earnings lower the yield); coverage is the market-cap
    share of firms with the fundamental available.
    """
    rows = []
    for item, name in (("ib_ttm", "ep"), ("ceq", "bm"), ("sale_ttm", "sp"), ("oibdp_ttm", "ebitda_p")):
        has = panel[item].notna()
        g = panel.assign(cap_has=panel["mktcap"].where(has), val=panel[item].where(has))
        agg = g.groupby("date").agg(val=("val", "sum"), cap_has=("cap_has", "sum"), cap=("mktcap", "sum"))
        rows.append(pd.DataFrame({name: agg["val"] / agg["cap_has"], f"{name}_coverage": agg["cap_has"] / agg["cap"]}))
    counts = panel.groupby("date").agg(n_firms=("gvkey", "size"), mktcap=("mktcap", "sum"))
    out = pd.concat([counts, *rows], axis=1).reset_index()
    out.insert(1, "universe", universe)
    return out


def index_valuation(index: pd.DataFrame, cpi: pd.DataFrame, eps_lag_months: int = 3,
                    cpi_lag_months: int = 1) -> pd.DataFrame:
    """Index-level E/P, dividend yield and CAPE with publication lags applied.

    At month-end t, EPS is the value dated t - eps_lag_months, CPI the value for
    t - cpi_lag_months. CAPE = real price / mean of 120 monthly real TTM EPS observations,
    each deflated by the CPI of its own month.
    """
    s = index.set_index(index["date"].dt.to_period("M")).sort_index()
    c = cpi.set_index(cpi["date"].dt.to_period("M"))["cpi"].sort_index()
    months = pd.period_range(s.index.min(), s.index.max(), freq="M")
    s = s.reindex(months)
    c = c.reindex(pd.period_range(min(c.index.min(), months.min()), max(c.index.max(), months.max()), freq="M"))
    eps = s["epsx12"].shift(eps_lag_months)
    div = s["dvpsxm"].shift(eps_lag_months)
    real_eps = eps / c.reindex(months).shift(eps_lag_months)
    cpi_known = c.shift(cpi_lag_months).reindex(months)
    out = pd.DataFrame({
        "date": s["date"],
        "price": s["prccm"],
        "eps_ttm": eps,
        "ep": eps / s["prccm"],
        "dy": div / s["prccm"],
        "cape": (s["prccm"] / cpi_known) / real_eps.rolling(120, min_periods=120).mean(),
    }, index=months)
    return out.dropna(subset=["date"]).reset_index(drop=True)
