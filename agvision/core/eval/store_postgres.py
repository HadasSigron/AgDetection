from __future__ import annotations
import json, time
from typing import Any, Dict, Iterable, List
import psycopg2
import psycopg2.extras

class PostgresRunsDB:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        return psycopg2.connect(self.dsn)

    # ----- Runs -----
    def create_run(self, *, task:str, domain:str, benchmark:str,
                   config_hash:str, model_hash:str, total_samples:int, run_dir:str) -> int:
        now = time.time()
        with self._connect() as db, db.cursor() as cur:
            cur.execute("""
              INSERT INTO runs(task,domain,benchmark,config_hash,model_hash,status,started_at,updated_at,total_samples,processed_samples,run_dir)
              VALUES (%s,%s,%s,%s,%s,'running',%s,%s,%s,0,%s)
              RETURNING id
            """, (task, domain, benchmark, config_hash, model_hash, now, now, total_samples, run_dir))
            run_id = cur.fetchone()[0]
            db.commit()
            return run_id

    def mark_run(self, run_id:int, *, status:str=None, processed_delta:int=0):
        now = time.time()
        with self._connect() as db, db.cursor() as cur:
            if status and processed_delta:
                cur.execute("""UPDATE runs SET status=%s, processed_samples=processed_samples+%s, updated_at=%s WHERE id=%s""",
                            (status, processed_delta, now, run_id))
            elif status:
                cur.execute("""UPDATE runs SET status=%s, updated_at=%s WHERE id=%s""",
                            (status, now, run_id))
            elif processed_delta:
                cur.execute("""UPDATE runs SET processed_samples=processed_samples+%s, updated_at=%s WHERE id=%s""",
                            (processed_delta, now, run_id))
            db.commit()

    def get_run(self, run_id:int) -> Dict[str, Any] | None:
        with self._connect() as db, db.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute("SELECT * FROM runs WHERE id=%s", (run_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    # ----- Batches -----
    def create_batches(self, run_id:int, n_batches:int):
        with self._connect() as db, db.cursor() as cur:
            for i in range(n_batches):
                cur.execute("""
                  INSERT INTO run_batches(run_id,batch_index,status)
                  VALUES (%s,%s,'pending')
                  ON CONFLICT(run_id,batch_index) DO NOTHING
                """, (run_id, i))
            db.commit()

    def mark_batch(self, run_id:int, batch_index:int, status:str):
        ts = time.time()
        with self._connect() as db, db.cursor() as cur:
            if status == "running":
                cur.execute("""UPDATE run_batches SET status='running', started_at=%s WHERE run_id=%s AND batch_index=%s""",
                            (ts, run_id, batch_index))
            elif status in ("done","failed"):
                cur.execute("""UPDATE run_batches SET status=%s, finished_at=%s WHERE run_id=%s AND batch_index=%s""",
                            (status, ts, run_id, batch_index))
            else:
                cur.execute("""UPDATE run_batches SET status=%s WHERE run_id=%s AND batch_index=%s""",
                            (status, run_id, batch_index))
            db.commit()

    def get_max_batch_index(self, run_id:int) -> int:
        with self._connect() as db, db.cursor() as cur:
            cur.execute(
                "SELECT MAX(batch_index) FROM run_batches WHERE run_id=%s",
                (run_id,),
            )
            row = cur.fetchone()
            return int(row[0]) if row and row[0] is not None else -1

    # ----- Samples -----
    def upsert_sample_pending(self, run_id:int, dataset_sample_id:str, sample_hash:str, batch_index:int):
        with self._connect() as db, db.cursor() as cur:
            cur.execute("""
              INSERT INTO run_samples(run_id,dataset_sample_id,sample_hash,status,batch_index)
              VALUES (%s,%s,%s,'pending',%s)
              ON CONFLICT(run_id,dataset_sample_id) DO UPDATE SET
                sample_hash=excluded.sample_hash,
                status='pending',
                batch_index=excluded.batch_index
            """, (run_id, dataset_sample_id, sample_hash, batch_index))
            db.commit()

    def mark_sample_done(self, run_id:int, dataset_sample_id:str, metrics:Dict[str,Any]):
        with self._connect() as db, db.cursor() as cur:
            cur.execute("""UPDATE run_samples SET status='done', metrics_json=%s WHERE run_id=%s AND dataset_sample_id=%s""",
                        (json.dumps(metrics, ensure_ascii=False), run_id, dataset_sample_id))
            db.commit()

    def mark_sample_skipped(self, run_id:int, dataset_sample_id:str, metrics:Dict[str,Any]):
        with self._connect() as db, db.cursor() as cur:
            cur.execute("""UPDATE run_samples SET status='skipped', metrics_json=%s WHERE run_id=%s AND dataset_sample_id=%s""",
                        (json.dumps(metrics, ensure_ascii=False), run_id, dataset_sample_id))
            db.commit()

    def iter_pending_samples(self, run_id:int, batch_index:int) -> Iterable[str]:
        with self._connect() as db, db.cursor() as cur:
            cur.execute("""
              SELECT dataset_sample_id FROM run_samples
              WHERE run_id=%s AND batch_index=%s AND status='pending'
              ORDER BY id
            """, (run_id, batch_index))
            for (sid,) in cur.fetchall():
                yield sid

    def fetch_all_metrics(self, run_id:int) -> List[Dict[str,Any]]:
        with self._connect() as db, db.cursor() as cur:
            cur.execute("""
              SELECT metrics_json FROM run_samples WHERE run_id=%s AND status IN ('done','skipped')
            """, (run_id,))
            out = []
            for (m,) in cur.fetchall():
                try:
                    out.append(json.loads(m))
                except Exception:
                    pass
            return out