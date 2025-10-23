# core/eval/db_utils.py
from pathlib import Path
from .store_postgres import PostgresRunsDB
from .store import RunsDB as SQLiteRunsDB

def open_runsdb(cfg, runs_root: Path):
    """
    פותח חיבור ל־RunsDB:
      - אם יש cfg.storage.runs_postgres_dsn → PostgresRunsDB (שרת)
      - אחרת → SQLiteRunsDB בתוך runs_root/.runs.sqlite (לוקאלי)
    מחזיר (db, backend_name)
    """
    dsn = getattr(getattr(cfg, "storage", object()), "runs_postgres_dsn", None)
    if dsn:
        return PostgresRunsDB(dsn=dsn), "postgres"
    return SQLiteRunsDB(runs_root / ".runs.sqlite"), "sqlite"