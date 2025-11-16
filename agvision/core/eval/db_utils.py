import os
from .store import RunsDB as SQLiteRunsDB
from .store_postgres import PostgresRunsDB
from pathlib import Path

def open_runsdb(cfg, runs_root: Path):
    """
    Open the RunsDB.
    Currently: always use PostgresRunsDB (PostgreSQL).
    Return (runsdb_instance, "postgres" or "sqlite")
    """
    # Force PostgreSQL runs DB
    return PostgresRunsDB(), "postgres"