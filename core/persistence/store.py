# core/persistence/store.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any
import json, sqlite3, time

@dataclass
class SampleKey:
    path: str
    mtime: float
    size: int

class ResultStore:
    """Lightweight sqlite store: per-sample partials + run summary."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self._ensure()

    def _ensure(self):
        cur = self.conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS sample_result (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT,
            path TEXT,
            key_mtime REAL,
            key_size INTEGER,
            pred_class INTEGER,
            prob REAL,
            created_at REAL
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS run_summary (
            run_id TEXT PRIMARY KEY,
            meta_json TEXT,
            metrics_json TEXT,
            created_at REAL
        )
        """)
        self.conn.commit()

    def upsert_sample(self, run_id: str, key: SampleKey, pred_class: int, prob: float):
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO sample_result(run_id, path, key_mtime, key_size, pred_class, prob, created_at)
            VALUES(?,?,?,?,?,?,?)
            """,
            (run_id, key.path, key.mtime, key.size, pred_class, prob, time.time()),
        )
        self.conn.commit()

    def save_summary(self, run_id: str, meta: Dict[str, Any], metrics: Dict[str, Any]):
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO run_summary(run_id, meta_json, metrics_json, created_at)
            VALUES(?,?,?,?)
            """,
            (run_id, json.dumps(meta), json.dumps(metrics), time.time()),
        )
        self.conn.commit()
