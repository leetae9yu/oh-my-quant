"""Raw data collectors. Each returns a tidy DataFrame; scripts/collect_data.py persists them."""
import io
import json
import urllib.request
from collections.abc import Iterable

import pandas as pd
import wrds

from omq.data.wrds_conn import query

_UA = {"User-Agent": "Mozilla/5.0"}
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
LBMA_GOLD_URL = "https://prices.lbma.org.uk/json/gold_pm.json"
BLS_CPI_URL = "https://download.bls.gov/pub/time.series/cu/cu.data.1.AllItems"
BLS_CPI_SERIES = "CUUR0000SA0"  # CPI-U, US city average, all items, not seasonally adjusted


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def crsp_daily(db: wrds.Connection, permnos: Iterable[int], start: str, end: str) -> pd.DataFrame:
    """Daily CRSP CIZ rows for the given permnos; ret is total return incl. distributions."""
    ids = ",".join(str(int(p)) for p in permnos)
    df = query(
        db,
        f"""
        select permno, dlycaldt as date, ticker,
               dlyret as ret, dlyretx as retx, dlyprc as prc, dlyorddivamt as div
        from crsp.dsf_v2
        where permno in ({ids}) and dlycaldt between '{start}' and '{end}'
        order by permno, dlycaldt
        """,
    )
    df["date"] = pd.to_datetime(df["date"])
    for col in ("ret", "retx", "prc", "div"):
        df[col] = df[col].astype(float)
    return df


def crsp_ordinary_distributions(
    db: wrds.Connection, permnos: Iterable[int], start: str, end: str
) -> pd.DataFrame:
    """Ordinary ETF distributions with both ex-date and actual payment date."""
    ids = ",".join(str(int(p)) for p in permnos)
    df = query(
        db,
        f"""
        select permno, disexdt as ex_date, dispaydt as pay_date, disdivamt as amount
        from crsp.stkdistributions
        where permno in ({ids}) and disordinaryflg = 'Y' and disdivamt > 0
          and disexdt between '{start}' and '{end}'
        order by permno, disexdt
        """,
    )
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    df["pay_date"] = pd.to_datetime(df["pay_date"])
    df["amount"] = df["amount"].astype(float)
    return df


def compustat_fx(db: wrds.Connection, currencies: Iterable[str], start: str) -> pd.DataFrame:
    """Compustat daily FX, quoted as units of `tocurd` per 1 GBP. All rate types are kept."""
    curs = ",".join(f"'{c}'" for c in currencies)
    df = query(
        db,
        f"""
        select datadate as date, tocurd, exrattpd, exratd
        from comp.g_exrt_dly
        where tocurd in ({curs}) and datadate >= '{start}'
        order by datadate, tocurd
        """,
    )
    df["date"] = pd.to_datetime(df["date"])
    df["exratd"] = df["exratd"].astype(float)
    return df


def compustat_index_monthly(db: wrds.Connection, gvkeyxs: Iterable[str], start: str) -> pd.DataFrame:
    """Compustat month-end index level, trailing-12m EPS, book value and dividends per share.

    Rows carry only the month-end date, not the date the fundamentals became public.
    """
    keys = ",".join(f"'{k}'" for k in gvkeyxs)
    df = query(
        db,
        f"""
        select gvkeyx, datadate as date, prccm, epsx12, bkvlps, dvpsxm
        from comp.idx_mth
        where gvkeyx in ({keys}) and datadate >= '{start}'
        order by gvkeyx, datadate
        """,
    )
    df["date"] = pd.to_datetime(df["date"])
    for col in ("prccm", "epsx12", "bkvlps", "dvpsxm"):
        df[col] = df[col].astype(float)
    return df


def compustat_index_members(db: wrds.Connection, gvkeyx: str) -> pd.DataFrame:
    """Historical constituent spells (thru is NaT while still a member)."""
    df = query(
        db,
        f"""
        select gvkey, iid, "from" as start, thru
        from comp.idxcst_his
        where gvkeyx = '{gvkeyx}'
        order by "from", gvkey
        """,
    )
    df["start"] = pd.to_datetime(df["start"])
    df["thru"] = pd.to_datetime(df["thru"])
    return df


FIRM_RATIO_COLS = (
    "mktcap", "price", "capei", "pe_exi", "pe_op_basic", "bm", "ptb", "ps", "pcf", "evm", "divyield",
)


def firm_valuation_ratios(db: wrds.Connection, gvkeys: Iterable[str], start: str) -> pd.DataFrame:
    """WRDS Financial Ratios Suite rows; public_date is when WRDS treats the ratio as known."""
    keys = ",".join(f"'{k}'" for k in gvkeys)
    cols = ", ".join(FIRM_RATIO_COLS)
    df = query(
        db,
        f"""
        select gvkey, permno, ticker, public_date, adate, qdate, {cols}
        from wrdsapps_finratio.firm_ratio
        where gvkey in ({keys}) and public_date >= '{start}'
        order by gvkey, public_date
        """,
    )
    for col in ("public_date", "adate", "qdate"):
        df[col] = pd.to_datetime(df[col])
    for col in FIRM_RATIO_COLS:
        df[col] = df[col].astype(float)
    return df


def _typed(df: pd.DataFrame, dates: Iterable[str], numbers: Iterable[str]) -> pd.DataFrame:
    for col in dates:
        df[col] = pd.to_datetime(df[col])
    for col in numbers:
        df[col] = df[col].astype(float)
    return df


CRSP_MONTHLY_NUMBERS = ("mthprc", "mthcap", "mthret", "mthretx", "shrout", "mthcumfacpr", "mthcumfacshr")


def crsp_monthly_equities(db: wrds.Connection, year: int) -> pd.DataFrame:
    """One calendar year of CRSP CIZ monthly common-equity rows (funds excluded).

    mthret already includes delisting returns in the CIZ format.
    """
    df = query(
        db,
        f"""
        select permno, permco, mthcaldt as date, ticker, siccd, primaryexch, sharetype,
               securitysubtype, usincflg, issuertype, mthdelflg, {", ".join(CRSP_MONTHLY_NUMBERS)}
        from crsp.msf_v2
        where securitytype = 'EQTY' and mthcaldt between '{year}-01-01' and '{year}-12-31'
        order by permno, mthcaldt
        """,
    )
    return _typed(df, ["date"], CRSP_MONTHLY_NUMBERS)


def ccm_links(db: wrds.Connection) -> pd.DataFrame:
    """CRSP-Compustat link history, standard LC/LU/LS links only (linkenddt NaT = open)."""
    df = query(
        db,
        """
        select gvkey, lpermno as permno, lpermco as permco, liid, linktype, linkprim,
               linkdt, linkenddt
        from crsp_a_ccm.ccmxpf_lnkhist
        where linktype in ('LC', 'LU', 'LS') and linkprim in ('P', 'C')
        order by gvkey, linkdt
        """,
    )
    df["permno"] = df["permno"].astype("Int64")
    df["permco"] = df["permco"].astype("Int64")
    return _typed(df, ["linkdt", "linkenddt"], [])


FUNDQ_NUMBERS = (
    "ibq", "niq", "epspxq", "epsfxq", "saleq", "oibdpq", "oiadpq", "xintq", "dvpsxq",
    "ceqq", "seqq", "pstkq", "txditcq", "atq", "ltq", "dlttq", "dlcq", "cheq",
    "cshoq", "cshprq", "ajexq", "prccq", "dvy", "oancfy", "capxy",
)


def compustat_quarterly(db: wrds.Connection, year: int) -> pd.DataFrame:
    """One calendar year (by datadate) of Compustat North America quarterly fundamentals.

    rdq is the earnings announcement date. Values are the current Compustat vintage, which
    can include restatements; they are not point-in-time snapshots. *y columns are
    fiscal year-to-date.
    """
    df = query(
        db,
        f"""
        select gvkey, datadate, fyearq, fqtr, fyr, rdq, pdateq, fdateq, curcdq, tic,
               {", ".join(FUNDQ_NUMBERS)}
        from comp.fundq
        where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
          and datadate between '{year}-01-01' and '{year}-12-31'
        order by gvkey, datadate
        """,
    )
    return _typed(df, ["datadate", "rdq", "pdateq", "fdateq"], FUNDQ_NUMBERS)


def frb_monthly_rates(db: wrds.Connection, start: str) -> pd.DataFrame:
    """FRB H.15 monthly averages (percent): 3-month T-bill, 10-year constant maturity, Baa."""
    df = query(
        db,
        f"""
        select date, tb3ms, gs10, baa
        from frb.rates_monthly
        where date >= '{start}'
        order by date
        """,
    )
    return _typed(df, ["date"], ["tb3ms", "gs10", "baa"])


def treasury_yields(years: Iterable[int]) -> pd.DataFrame:
    """US Treasury daily par yield curve (percent). Tenor columns vary by year; union is kept."""
    frames = []
    for year in years:
        df = pd.read_csv(io.BytesIO(_get(TREASURY_URL.format(year=year))))
        df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True).rename(columns={"Date": "date"})
    return out.sort_values("date").reset_index(drop=True)


def parse_bls_cpi(text: str, series_id: str = BLS_CPI_SERIES) -> pd.DataFrame:
    """Monthly values of one series from a BLS time.series flat file (annual M13 rows dropped).

    Unpublished months (value "-", e.g. 2025-10 CPI) stay as NaN with their footnote code.
    """
    df = pd.read_csv(io.StringIO(text), sep="\t", dtype=str)
    df.columns = df.columns.str.strip()
    df = df.apply(lambda col: col.str.strip())
    df = df.loc[(df["series_id"] == series_id) & df["period"].str.match(r"^M(0[1-9]|1[0-2])$")]
    if df.empty:
        raise ValueError(f"BLS file has no monthly rows for {series_id}")
    out = pd.DataFrame({
        "date": pd.to_datetime(df["year"] + "-" + df["period"].str[1:] + "-01"),
        "cpi": pd.to_numeric(df["value"].replace("-", None), errors="raise"),
        "footnote": df["footnote_codes"].fillna(""),
    })
    if out["date"].duplicated().any():
        raise ValueError(f"Duplicate BLS months for {series_id}")
    return out.sort_values("date").reset_index(drop=True)


def bls_cpi(contact_email: str) -> pd.DataFrame:
    """CPI-U NSA monthly index (1982-84=100). BLS rejects anonymous bots, so send a contact."""
    req = urllib.request.Request(
        BLS_CPI_URL, headers={"User-Agent": f"oh-my-quant research ({contact_email})"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return parse_bls_cpi(resp.read().decode("utf-8"))


def lbma_gold() -> pd.DataFrame:
    """LBMA Gold Price PM fixing, daily since 1968, in USD / GBP / EUR per troy ounce."""
    rows = json.loads(_get(LBMA_GOLD_URL))
    df = pd.DataFrame(
        [(r["d"], *r["v"]) for r in rows], columns=["date", "usd", "gbp", "eur"]
    )
    df["date"] = pd.to_datetime(df["date"])
    return df
