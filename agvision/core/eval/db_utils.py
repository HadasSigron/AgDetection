# core/eval/db_utils.py
from pathlib import Path
from .store_postgres import PostgresRunsDB
from .store import RunsDB as SQLiteRunsDB

def open_runsdb(cfg, runs_root: Path):
    """
    Open the RunsDB according to cfg.
    If cfg.storage.runs_postgres_dsn is set, use PostgresRunsDB; else SQLiteRunsDB.
    Return (runsdb_instance, "postgres" or "sqlite")
    """
    dsn = getattr(getattr(cfg, "storage", object()), "runs_postgres_dsn", None)
    if dsn:
        return PostgresRunsDB(dsn=dsn), "postgres"
    return SQLiteRunsDB(runs_root / ".runs.sqlite"), "sqlite"