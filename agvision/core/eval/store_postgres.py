from __future__ import annotations
import json
import time
from typing import Any, Dict, Iterable, List, Optional

# Update this import path based on your project layout
from agvision.core.db.client import DBClient


class PostgresRunsDB:
    """
    Handles interaction with runs / run_batches / run_samples tables
    while using the SAME connection pool & transaction manager as DBClient.
    """

    def __init__(self, db_client: Optional[DBClient] = None):
        # Reuse the global DBClient (connection pool), or create one if missing
        self.db = db_client or DBClient()

    # -------------------- RUNS --------------------
    def create_run(
        self,
        *,
        task: str,
        domain: str,
        benchmark: str,
        config_hash: str,
        model_hash: str,
        total_samples: int,
        run_dir: str
    ) -> int:
        """
        Insert a new run row and return its integer run_id.
        Uses time.time() timestamps to preserve original schema.
        """
        now = time.time()
        with self.db.transaction() as cur:
            cur.execute(
                """
                INSERT INTO runs(
                    task,
                    domain,
                    benchmark,
                    config_hash,
                    model_hash,
                    status,
                    started_at,
                    updated_at,
                    total_samples,
                    processed_samples,
                    run_dir
                )
                VALUES (%s, %s, %s, %s, %s, 'running', %s, %s, %s, 0, %s)
                RETURNING id
                """,
                (task, domain, benchmark, config_hash, model_hash, now, now, total_samples, run_dir),
            )
            row = cur.fetchone()
            return int(row["id"])

    def mark_run(self, run_id: int, *, status: str | None = None, processed_delta: int = 0) -> None:
        """
        Update run status and/or increment processed_samples.
        """
        now = time.time()
        with self.db.transaction() as cur:
            if status and processed_delta:
                cur.execute(
                    """
                    UPDATE runs
                    SET status = %s,
                        processed_samples = processed_samples + %s,
                        updated_at = %s
                    WHERE id = %s
                    """,
                    (status, processed_delta, now, run_id),
                )
            elif status:
                cur.execute(
                    """
                    UPDATE runs
                    SET status = %s,
                        updated_at = %s
                    WHERE id = %s
                    """,
                    (status, now, run_id),
                )
            elif processed_delta:
                cur.execute(
                    """
                    UPDATE runs
                    SET processed_samples = processed_samples + %s,
                        updated_at = %s
                    WHERE id = %s
                    """,
                    (processed_delta, now, run_id),
                )

    def get_run(self, run_id: int) -> Dict[str, Any] | None:
        """
        Return the run row as a dict or None if not found.
        """
        with self.db.transaction() as cur:
            cur.execute("SELECT * FROM runs WHERE id = %s", (run_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    # -------------------- BATCHES --------------------
    def create_batches(self, run_id: int, n_batches: int) -> None:
        """
        Pre-create batch records for a run.
        ON CONFLICT ensures no duplicates per (run_id, batch_index).
        """
        with self.db.transaction() as cur:
            for i in range(n_batches):
                cur.execute(
                    """
                    INSERT INTO run_batches(run_id, batch_index, status)
                    VALUES (%s, %s, 'pending')
                    ON CONFLICT (run_id, batch_index) DO NOTHING
                    """,
                    (run_id, i),
                )

    def mark_batch(self, run_id: int, batch_index: int, status: str) -> None:
        """
        Update the status of a batch.
        Sets started_at or finished_at when appropriate.
        """
        ts = time.time()
        with self.db.transaction() as cur:
            if status == "running":
                cur.execute(
                    """
                    UPDATE run_batches
                    SET status = 'running',
                        started_at = %s
                    WHERE run_id = %s AND batch_index = %s
                    """,
                    (ts, run_id, batch_index),
                )
            elif status in ("done", "failed"):
                cur.execute(
                    """
                    UPDATE run_batches
                    SET status = %s,
                        finished_at = %s
                    WHERE run_id = %s AND batch_index = %s
                    """,
                    (status, ts, run_id, batch_index),
                )
            else:
                cur.execute(
                    """
                    UPDATE run_batches
                    SET status = %s
                    WHERE run_id = %s AND batch_index = %s
                    """,
                    (status, run_id, batch_index),
                )

    def get_max_batch_index(self, run_id: int) -> int:
        """
        Return the highest batch_index for the given run,
        or -1 if no batches exist.
        """
        with self.db.transaction() as cur:
            cur.execute(
                """
                SELECT MAX(batch_index) AS max_batch_index
                FROM run_batches
                WHERE run_id = %s
                """,
                (run_id,),
            )
            row = cur.fetchone()
            return int(row["max_batch_index"]) if row and row["max_batch_index"] is not None else -1

    # -------------------- SAMPLES --------------------
    def upsert_sample_pending(
        self,
        run_id: int,
        dataset_sample_id: str,
        sample_hash: str,
        batch_index: int,
    ) -> None:
        """
        Insert or update a sample record as 'pending'.
        """
        with self.db.transaction() as cur:
            cur.execute(
                """
                INSERT INTO run_samples(
                    run_id,
                    dataset_sample_id,
                    sample_hash,
                    status,
                    batch_index
                )
                VALUES (%s, %s, %s, 'pending', %s)
                ON CONFLICT (run_id, dataset_sample_id) DO UPDATE
                SET sample_hash = EXCLUDED.sample_hash,
                    status = 'pending',
                    batch_index = EXCLUDED.batch_index
                """,
                (run_id, dataset_sample_id, sample_hash, batch_index),
            )

    def mark_sample_done(self, run_id: int, dataset_sample_id: str, metrics: Dict[str, Any]) -> None:
        """
        Mark a sample as done and store its metrics_json.
        """
        with self.db.transaction() as cur:
            cur.execute(
                """
                UPDATE run_samples
                SET status = 'done',
                    metrics_json = %s
                WHERE run_id = %s AND dataset_sample_id = %s
                """,
                (json.dumps(metrics, ensure_ascii=False), run_id, dataset_sample_id),
            )

    def mark_sample_skipped(self, run_id: int, dataset_sample_id: str, metrics: Dict[str, Any]) -> None:
        """
        Mark a sample as skipped and store its metrics_json.
        """
        with self.db.transaction() as cur:
            cur.execute(
                """
                UPDATE run_samples
                SET status = 'skipped',
                    metrics_json = %s
                WHERE run_id = %s AND dataset_sample_id = %s
                """,
                (json.dumps(metrics, ensure_ascii=False), run_id, dataset_sample_id),
            )

    def iter_pending_samples(self, run_id: int, batch_index: int) -> Iterable[str]:
        """
        Yield dataset_sample_id values for all 'pending' samples in a batch.
        """
        with self.db.transaction() as cur:
            cur.execute(
                """
                SELECT dataset_sample_id
                FROM run_samples
                WHERE run_id = %s
                  AND batch_index = %s
                  AND status = 'pending'
                ORDER BY id
                """,
                (run_id, batch_index),
            )
            rows = cur.fetchall() or []
            for row in rows:
                yield row["dataset_sample_id"]

    def fetch_all_metrics(self, run_id: int) -> List[Dict[str, Any]]:
        """
        Return a list of dictionaries containing metrics_json
        from all samples that are done or skipped.
        """
        with self.db.transaction() as cur:
            cur.execute(
                """
                SELECT metrics_json
                FROM run_samples
                WHERE run_id = %s
                  AND status IN ('done', 'skipped')
                """,
                (run_id,),
            )
            rows = cur.fetchall() or []
            results: List[Dict[str, Any]] = []

            for row in rows:
                raw = row["metrics_json"]
                try:
                    results.append(json.loads(raw))
                except Exception:
                    # Skip malformed JSON entries
                    pass

            return results
