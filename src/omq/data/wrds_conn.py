"""WRDS connection that reuses credentials stored in ~/.pgpass by scripts/wrds_login.py."""
from pathlib import Path

import pandas as pd
import wrds
from sqlalchemy.engine import Connection

WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"


def wrds_username() -> str:
    pgpass = Path.home() / ".pgpass"
    for line in pgpass.read_text().splitlines():
        host, _port, _db, user, _pw = line.split(":", 4)
        if host == WRDS_HOST:
            return user
    raise RuntimeError("No WRDS entry in ~/.pgpass; run scripts/wrds_login.py first")


def connect() -> wrds.Connection:
    return wrds.Connection(wrds_username=wrds_username())


def query(db: wrds.Connection, sql: str) -> pd.DataFrame:
    """Run SQL on the raw DBAPI connection.

    wrds pins SQLAlchemy<2, which pandas>=2.2 no longer accepts in read_sql,
    so db.raw_sql() fails; this bypasses pandas' SQL layer entirely.
    """
    conn = db.connection
    dbapi = conn.connection if isinstance(conn, Connection) else None
    if dbapi is None:
        raise RuntimeError("WRDS connection is not open")
    with dbapi.cursor() as cur:
        cur.execute(sql)
        cols = [c[0] for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)
