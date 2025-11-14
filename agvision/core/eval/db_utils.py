import os
from .store import RunsDB as SQLiteRunsDB
from .store_postgres import PostgresRunsDB
from pathlib import Path

# def open_runsdb(cfg, runs_root):
#     # If AG_DB_HOST is defined → we assume PostgreSQL is available
#     if os.getenv("AG_DB_HOST"):
#         return PostgresRunsDB(), "postgres"

#     # else fallback to local SQLite
#     return SQLiteRunsDB(runs_root / ".runs.sqlite"), "sqlite"


def open_runsdb(cfg, runs_root: Path):
    """
    Open the RunsDB.
    Currently: always use PostgresRunsDB (PostgreSQL).
    Return (runsdb_instance, "postgres" or "sqlite")
    """
    # Force PostgreSQL runs DB
    return PostgresRunsDB(), "postgres"