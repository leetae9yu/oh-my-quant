"""Report which CRSP tables this account can read and how fresh they are."""
from omq.data.wrds_conn import connect, query

TICKERS = ("SGOV", "BIL", "TLT", "GLD", "IAU", "SPY", "VOO", "QQQ")

db = connect()
libs = sorted(l for l in (db.list_libraries() or []) if "crsp" in l or "tfn" in l or "comp" in l)
print("libraries:", libs)
for lib in [l for l in libs if l.startswith("crsp")]:
    try:
        print(f"{lib}:", sorted(db.list_tables(lib) or []))
    except Exception as e:  # report and continue: access varies per library
        print(f"{lib}: ERROR {e}")

checks = {
    "dsf_v2 (CIZ daily)": "select max(dlycaldt) as last from crsp.dsf_v2",
    "dsf (legacy daily)": "select max(date) as last from crsp.dsf",
    "dsp500 (S&P500 idx)": "select max(caldt) as last from crsp.dsp500",
    "tfz_dly (tsy fixed-term)": "select max(caldt) as last from crsp.tfz_dly",
}
for name, sql in checks.items():
    try:
        print(name, "->", query(db, sql).iloc[0, 0])
    except Exception as e:
        print(name, "-> ERROR", str(e).splitlines()[0])

tick = ",".join(f"'{t}'" for t in TICKERS)
for name, sql in {
    "v2 tickers": f"select ticker, permno, min(secinfostartdt) as start, max(secinfoenddt) as end "
                  f"from crsp.stksecurityinfohist where ticker in ({tick}) group by ticker, permno order by ticker",
    "legacy tickers": f"select ticker, permno, min(namedt) as start, max(nameenddt) as end "
                      f"from crsp.stocknames where ticker in ({tick}) group by ticker, permno order by ticker",
}.items():
    try:
        print(name, "\n", query(db, sql).to_string())
    except Exception as e:
        print(name, "-> ERROR", str(e).splitlines()[0])
db.close()
