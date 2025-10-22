# """SQLite-backed cache for incremental evaluation."""
# from __future__ import annotations
# import sqlite3
# import json
# import time
# from pathlib import Path
# from typing import Any, Optional

# class CacheStore:
#     """
#     Tiny key-value store:
#     - key: unique hash for (image + model + config)
#     - value: serialized prediction (JSON string)
#     Backed by a single SQLite file on disk.
#     """
#     def __init__(self, db_path: Path | str):
#         self.db_path = Path(db_path)
#         self.db_path.parent.mkdir(parents=True, exist_ok=True)
#         self._ensure_schema()

#     def _ensure_schema(self) -> None:
#         """Create the table if it does not exist and set a safe journal mode."""
#         with sqlite3.connect(self.db_path) as db:
#             db.execute("""
#                 CREATE TABLE IF NOT EXISTS cache (
#                     key TEXT PRIMARY KEY,
#                     value TEXT NOT NULL,
#                     updated_at REAL NOT NULL
#                 )
#             """)
#             db.execute("PRAGMA journal_mode=WAL")

#     def get(self, key: str) -> Optional[Any]:
#         """Fetch a prediction by key; return parsed JSON or None if missing."""
#         with sqlite3.connect(self.db_path) as db:
#             cur = db.execute("SELECT value FROM cache WHERE key=?", (key,))
#             row = cur.fetchone()
#             return json.loads(row[0]) if row else None

#     def put(self, key: str, value: Any) -> None:
#         """Insert or update a prediction for key."""
#         payload = json.dumps(value, ensure_ascii=False)
#         ts = time.time()
#         with sqlite3.connect(self.db_path) as db:
#             db.execute(
#                 "REPLACE INTO cache(key, value, updated_at) VALUES (?, ?, ?)",
#                 (key, payload, ts),
#             )




"""SQLite-backed stores: (1) per-sample cache, (2) runs/batches/samples status."""
from __future__ import annotations
import sqlite3
import json
import time
from pathlib import Path
from typing import Any, Optional, Iterable, List, Dict, Tuple

# -------------------------
# Per-sample predictions cache (unchanged API)
# -------------------------
class CacheStore:
    """
    Tiny key-value store:
    - key: unique hash for (image + model + config)
    - value: serialized prediction (JSON string)
    Backed by a single SQLite file on disk.
    """
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with sqlite3.connect(self.db_path) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            db.execute("PRAGMA journal_mode=WAL")

    def get(self, key: str) -> Optional[Any]:
        with sqlite3.connect(self.db_path) as db:
            cur = db.execute("SELECT value FROM cache WHERE key=?", (key,))
            row = cur.fetchone()
            return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        ts = time.time()
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "REPLACE INTO cache(key, value, updated_at) VALUES (?, ?, ?)",
                (key, payload, ts),
            )

# -------------------------
# Runs DB (status of runs/batches/samples)
# -------------------------
class RunsDB:
    """
    Status DB for runs/batches/samples in a single SQLite file:
    - runs:           one row per evaluation run
    - run_batches:    one row per batch in a run
    - run_samples:    one row per dataset sample in a run
    """
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with sqlite3.connect(self.db_path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY,
                task TEXT NOT NULL,
                domain TEXT NOT NULL,
                benchmark TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                model_hash  TEXT NOT NULL,
                status TEXT NOT NULL,          -- queued/running/paused/completed/failed
                started_at REAL,
                updated_at REAL,
                total_samples INTEGER NOT NULL DEFAULT 0,
                processed_samples INTEGER NOT NULL DEFAULT 0,
                run_dir TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS run_batches (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                batch_index INTEGER NOT NULL,
                status TEXT NOT NULL,          -- pending/running/done/failed
                started_at REAL,
                finished_at REAL,
                UNIQUE(run_id, batch_index)
            );

            CREATE TABLE IF NOT EXISTS run_samples (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                dataset_sample_id TEXT NOT NULL,
                sample_hash TEXT NOT NULL,
                status TEXT NOT NULL,          -- pending/done/skipped/failed
                batch_index INTEGER NOT NULL,
                metrics_json TEXT,
                error TEXT,
                UNIQUE(run_id, dataset_sample_id)
            );

            CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
            CREATE INDEX IF NOT EXISTS idx_rs_run ON run_samples(run_id, status);
            """)

    # ---------- Runs ----------
    def create_run(self, *, task:str, domain:str, benchmark:str,
                   config_hash:str, model_hash:str, total_samples:int, run_dir:str) -> int:
        now = time.time()
        with sqlite3.connect(self.db_path) as db:
            cur = db.execute("""
              INSERT INTO runs(task,domain,benchmark,config_hash,model_hash,status,started_at,updated_at,total_samples,processed_samples,run_dir)
              VALUES (?,?,?,?,?,'running',?,?,?,0,?)
            """, (task, domain, benchmark, config_hash, model_hash, now, now, total_samples, run_dir))
            return cur.lastrowid

    def mark_run(self, run_id:int, *, status:str=None, processed_delta:int=0):
        with sqlite3.connect(self.db_path) as db:
            if status is None and processed_delta:
                db.execute("""UPDATE runs SET processed_samples = processed_samples + ?, updated_at=? WHERE id=?""",
                           (processed_delta, time.time(), run_id))
            elif status is not None and not processed_delta:
                db.execute("""UPDATE runs SET status=?, updated_at=? WHERE id=?""",
                           (status, time.time(), run_id))
            else:
                db.execute("""UPDATE runs SET status=?, processed_samples = processed_samples + ?, updated_at=? WHERE id=?""",
                           (status, processed_delta, time.time(), run_id))

    def get_run(self, run_id:int) -> Dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as db:
            cur = db.execute("SELECT * FROM runs WHERE id=?", (run_id,))
            row = cur.fetchone()
            if not row: 
                return None
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, row))

    # ---------- Batches ----------
    def create_batches(self, run_id:int, n_batches:int):
        with sqlite3.connect(self.db_path) as db:
            db.executemany(
                "INSERT OR IGNORE INTO run_batches(run_id,batch_index,status) VALUES (?,?, 'pending')",
                [(run_id, i) for i in range(n_batches)]
            )

    def mark_batch(self, run_id:int, batch_index:int, status:str):
        ts = time.time()
        with sqlite3.connect(self.db_path) as db:
            if status == "running":
                db.execute("""UPDATE run_batches SET status='running', started_at=? WHERE run_id=? AND batch_index=?""",
                           (ts, run_id, batch_index))
            elif status in ("done","failed"):
                db.execute("""UPDATE run_batches SET status=?, finished_at=? WHERE run_id=? AND batch_index=?""",
                           (status, ts, run_id, batch_index))
            else:
                db.execute("""UPDATE run_batches SET status=?, finished_at=NULL WHERE run_id=? AND batch_index=?""",
                           (status, run_id, batch_index))

    # ---------- Samples ----------
    def upsert_sample_pending(self, run_id:int, dataset_sample_id:str, sample_hash:str, batch_index:int):
        with sqlite3.connect(self.db_path) as db:
            db.execute("""
              INSERT INTO run_samples(run_id,dataset_sample_id,sample_hash,status,batch_index)
              VALUES (?,?,?,?,?)
              ON CONFLICT(run_id, dataset_sample_id) DO UPDATE SET
                sample_hash=excluded.sample_hash,
                status='pending',
                batch_index=excluded.batch_index
            """, (run_id, dataset_sample_id, sample_hash, 'pending', batch_index))

    def mark_sample_done(self, run_id:int, dataset_sample_id:str, metrics:Dict[str,Any]):
        with sqlite3.connect(self.db_path) as db:
            db.execute("""
              UPDATE run_samples SET status='done', metrics_json=? WHERE run_id=? AND dataset_sample_id=?
            """, (json.dumps(metrics, ensure_ascii=False), run_id, dataset_sample_id))

    def mark_sample_skipped(self, run_id:int, dataset_sample_id:str, metrics:Dict[str,Any]):
        with sqlite3.connect(self.db_path) as db:
            db.execute("""
              UPDATE run_samples SET status='skipped', metrics_json=? WHERE run_id=? AND dataset_sample_id=?
            """, (json.dumps(metrics, ensure_ascii=False), run_id, dataset_sample_id))

    def iter_pending_samples(self, run_id:int, batch_index:int) -> Iterable[Tuple[str]]:
        with sqlite3.connect(self.db_path) as db:
            cur = db.execute("""
              SELECT dataset_sample_id FROM run_samples
              WHERE run_id=? AND batch_index=? AND status='pending'
              ORDER BY id
            """, (run_id, batch_index))
            for (sid,) in cur.fetchall():
                yield sid

    def fetch_all_metrics(self, run_id:int) -> List[Dict[str,Any]]:
        with sqlite3.connect(self.db_path) as db:
            cur = db.execute("""
              SELECT metrics_json FROM run_samples WHERE run_id=? AND status IN ('done','skipped')
            """, (run_id,))
            out = []
            for (m,) in cur.fetchall():
                try:
                    out.append(json.loads(m))
                except Exception:
                    pass
            return out
