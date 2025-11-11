"""
Database connection and operations module (JOBS-only; RUNS removed).
"""
from __future__ import annotations

import os
import json
import uuid
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from psycopg2.pool import SimpleConnectionPool
from psycopg2.extras import RealDictCursor

# Safe JSON conversion for Paths/Enums/etc.
from agvision.core.utils.jsonify import to_jsonable

log = logging.getLogger(__name__)


class TaskType(str, Enum):
    DETECTION = 'detection'
    SEGMENTATION = 'segmentation'
    CLASSIFICATION = 'classification'


class Domain(str, Enum):
    WEED = 'weed'
    PLANT_DISEASE = 'plant_disease'
    FRUIT = 'fruit'
    UAV = 'uav'


class JobStatus(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


@dataclass
class JobProgress:
    """Progress information for a job."""
    total: int
    completed: int
    current_file: Optional[str] = None
    eta_seconds: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'total': self.total,
            'completed': self.completed,
            'current_file': self.current_file,
            'eta_seconds': self.eta_seconds,
        }


def _coerce_uuid(value):
    """
    Accept uuid.UUID | str | bytes | None and return a string (or None).
    Returning str sidesteps psycopg2 UUID adaptation issues.
    """
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return value.decode()
    if isinstance(value, str):
        uuid.UUID(value)  # validate
        return value
    return str(value)


class DBClient:
    """PostgreSQL database client for AGDetection (jobs-first)."""

    def __init__(self):
        """Initialize database connection pool using environment variables."""
        db_host = os.getenv("AG_DB_HOST", "localhost")
        db_port = os.getenv("AG_DB_PORT", 5432)
        db_name = os.getenv("AG_DB_NAME", "agdetection")
        db_user = os.getenv("AG_DB_USER", "aguser")
        db_password = os.getenv("AG_DB_PASSWORD") or "agpassword"

        print(f"Connecting to DB at {db_host}:{db_port}, db: {db_name}, user: {db_user}")
        if not db_password:
            raise RuntimeError("Database password not supplied in AG_DB_PASSWORD env var")

        try:
            self.pool = SimpleConnectionPool(
                minconn=1,
                maxconn=10,
                host=db_host,
                port=db_port,
                dbname=db_name,
                user=db_user,
                password=db_password,
                cursor_factory=RealDictCursor,
            )
        except Exception as e:
            print(f"Connection pool creation error: {e}")
            raise

    @contextmanager
    def transaction(self):
        """
        Context manager for database transactions. Yields a cursor (RealDictCursor).
        Usage:
            with db.transaction() as cur:
                cur.execute(...)
                cur.fetchone() / cur.fetchall()
        """
        conn = self.pool.getconn()
        try:
            conn.autocommit = False
            cur = conn.cursor()
            try:
                yield cur
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cur.close()
        finally:
            conn.autocommit = True
            self.pool.putconn(conn)

    # ------------------------------
    # MODELS / BENCHMARKS lookups
    # ------------------------------
    def get_model_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        query = """
        SELECT id, name, format, task, domain, path, arch, metadata
        FROM models WHERE name = %s LIMIT 1;
        """
        with self.transaction() as cur:
            cur.execute(query, (name,))
            row = cur.fetchone()
            if row and isinstance(row.get("metadata"), str):
                row["metadata"] = json.loads(row["metadata"])
            return row

    def get_model_by_path(self, path: str) -> Optional[Dict[str, Any]]:
        query = """
        SELECT id, name, format, task, domain, path, arch, metadata
        FROM models WHERE path = %s LIMIT 1;
        """
        with self.transaction() as cur:
            cur.execute(query, (path,))
            row = cur.fetchone()
            if row and isinstance(row.get("metadata"), str):
                row["metadata"] = json.loads(row["metadata"])
            return row

    def get_benchmark_by_name_domain(self, name: str, domain: str) -> Optional[Dict[str, Any]]:
        query = """
        SELECT id, name, task, domain, path, metadata, dataset_kind
        FROM benchmarks WHERE name = %s AND domain = %s LIMIT 1;
        """
        with self.transaction() as cur:
            cur.execute(query, (name, domain))
            row = cur.fetchone()
            if not row:
                return None
            md = row.get("metadata") or {}
            if isinstance(md, str):
                md = json.loads(md)
            row["dataset_config"] = (md or {}).get("dataset", {}) or {}
            row["eval_config"] = (md or {}).get("eval", {}) or {}
            return row

    def get_benchmark(self, benchmark_id: Union[uuid.UUID, str]) -> Optional[Dict[str, Any]]:
        benchmark_id = _coerce_uuid(benchmark_id)
        query = """
        SELECT id, name, task, domain, path, metadata, dataset_kind,
               created_at, updated_at, created_by
        FROM benchmarks
        WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (benchmark_id,))
            row = cur.fetchone()
            if not row:
                return None
            md = row.get("metadata") or {}
            if isinstance(md, str):
                md = json.loads(md)
            row["dataset_config"] = (md or {}).get("dataset", {}) or {}
            row["eval_config"] = (md or {}).get("eval", {}) or {}
            return row
    # ------------------------------
    # BENCHMARKS admin
    # ------------------------------
# core/db/client.py

    def create_benchmark(
        self,
        *,
        name: str,
        task: Union[str, TaskType],
        domain: Union[str, Domain],
        path: str,
        # UI-friendly fields:
        dataset_config: Optional[Dict[str, Any]] = None,
        eval_config: Optional[Dict[str, Any]] = None,
        # Back-compat:
        metadata: Optional[Dict[str, Any]] = None,
        dataset_kind: str = "unknown",
        created_by: Optional[Union[str, uuid.UUID]] = None,
    ) -> tuple[str, str]:
        """
        Upsert a benchmark and return (id, action).
        action ∈ {'created','updated','skipped'}.
        We explicitly compare current vs incoming values to detect 'skipped'.
        """
        # Normalize enums to strings
        task_str = getattr(task, "value", task)
        domain_str = getattr(domain, "value", domain)

        # Merge incoming pieces into a single metadata dict
        meta: Dict[str, Any] = {}
        if isinstance(metadata, dict):
            meta.update(metadata)
        if dataset_config is not None:
            meta["dataset"] = to_jsonable(dataset_config)
        if eval_config is not None:
            meta["eval"] = to_jsonable(eval_config)

        created_by_uuid = _coerce_uuid(created_by) if created_by else None
        meta_json = json.dumps(to_jsonable(meta or {}))

        # 1) Check if row exists
        with self.transaction() as cur:
            cur.execute(
                """
                SELECT id, task, domain, path, metadata, dataset_kind
                FROM benchmarks
                WHERE name = %s AND domain = %s
                LIMIT 1;
                """,
                (name, str(domain_str)),
            )
            row = cur.fetchone()

            # 2) If exists → detect 'skipped' vs 'updated'
            if row:
                # Convert metadata to canonical Python object for robust comparison
                current_meta = row.get("metadata") or {}
                if isinstance(current_meta, str):
                    current_meta = json.loads(current_meta)

                is_same = (
                    str(row.get("task") or "") == str(task_str or "") and
                    str(row.get("path") or "") == str(path or "") and
                    str(row.get("dataset_kind") or "") == str(dataset_kind or "") and
                    current_meta == (meta or {})
                )

                if is_same:
                    # Nothing to change
                    return str(row["id"]), "skipped"

                # Apply update
                cur.execute(
                    """
                    UPDATE benchmarks
                    SET task = %s,
                        path = %s,
                        metadata = %s,
                        dataset_kind = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = %s
                    RETURNING id;
                    """,
                    (str(task_str), str(path), meta_json, str(dataset_kind), row["id"]),
                )
                updated = cur.fetchone()
                return str(updated["id"]), "updated"

            # 3) Not exists → insert
            cur.execute(
                """
                INSERT INTO benchmarks
                    (id, name, task, domain, path, metadata, dataset_kind, created_by, created_at, updated_at)
                VALUES
                    (uuid_generate_v4(), %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                RETURNING id;
                """,
                (name, str(task_str), str(domain_str), str(path), meta_json, str(dataset_kind), created_by_uuid),
            )
            created = cur.fetchone()
            return str(created["id"]), "created"

    # ------------------------------
    # JOBS (primary execution record)
    # ------------------------------
    def create_job(
        self,
        model_id: Union[str, uuid.UUID],
        benchmark_id: Union[str, uuid.UUID],
        config: Dict[str, Any],
        run_id_hint: Optional[str] = None,  # kept for backward-compatibility; ignored
    ) -> str:
        """
        Create a new job. Returns job id (UUID as string).
        """
        model_id = _coerce_uuid(model_id)
        benchmark_id = _coerce_uuid(benchmark_id)

        query = """
        INSERT INTO jobs (
            model_id, benchmark_id, status, config, started_at, created_at, updated_at
        ) VALUES (
            %s, %s, 'running', %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
        ) RETURNING id;
        """
        with self.transaction() as cur:
            cur.execute(query, (model_id, benchmark_id, json.dumps(to_jsonable(config))))
            result = cur.fetchone()
            return str(result['id'])

    def get_job(self, job_id: Union[str, uuid.UUID]) -> Optional[Dict[str, Any]]:
        job_id = _coerce_uuid(job_id)
        query = """
        SELECT id, model_id, benchmark_id, status, progress, metrics, config,
               started_at, completed_at, created_at, updated_at
        FROM jobs
        WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (job_id,))
            result = cur.fetchone()
            if result:
                if isinstance(result.get('config'), str):
                    result['config'] = json.loads(result['config'])
                if isinstance(result.get('metrics'), str):
                    result['metrics'] = json.loads(result['metrics'])
                if isinstance(result.get('progress'), str):
                    result['progress'] = json.loads(result['progress'])
            return result

    def update_job_status(
        self,
        job_id: Union[str, uuid.UUID],
        status: str,
        *,
        error_message: Optional[str] = None,
        progress: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Update job status (+ optional progress and error_message).
        """
        job_id = _coerce_uuid(job_id)
        updates = {"status": status}
        if error_message is not None:
            updates["metrics"] = json.dumps({"error": error_message})
        if progress is not None:
            updates["progress"] = json.dumps(to_jsonable(progress))

        if status == JobStatus.RUNNING.value:
            updates["started_at"] = "CURRENT_TIMESTAMP"
        elif status in (JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value):
            updates["completed_at"] = "CURRENT_TIMESTAMP"

        set_clauses = []
        values: List[Any] = []
        for key, value in updates.items():
            if key in ("started_at", "completed_at"):
                set_clauses.append(f"{key} = {value}")
            else:
                set_clauses.append(f"{key} = %s")
                values.append(value)
        set_clauses.append("updated_at = CURRENT_TIMESTAMP")

        query = f"UPDATE jobs SET {', '.join(set_clauses)} WHERE id = %s RETURNING id;"
        values.append(job_id)

        with self.transaction() as cur:
            cur.execute(query, tuple(values))
            return cur.fetchone() is not None

    def save_job_results(
        self,
        job_id: Union[str, uuid.UUID],
        *,
        metrics: Optional[Dict[str, Any]] = None,
        status: str = JobStatus.COMPLETED.value,
    ) -> bool:
        """
        Save final results to jobs (metrics JSON + status).
        """
        job_id = _coerce_uuid(job_id)

        updates: Dict[str, Any] = {"status": status}
        if metrics is not None:
            updates["metrics"] = json.dumps(to_jsonable(metrics))
        if status in (JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value):
            updates["completed_at"] = "CURRENT_TIMESTAMP"

        set_clauses = []
        values: List[Any] = []
        for key, value in updates.items():
            if key == "completed_at":
                set_clauses.append(f"{key} = {value}")
            else:
                set_clauses.append(f"{key} = %s")
                values.append(value)
        set_clauses.append("updated_at = CURRENT_TIMESTAMP")

        query = f"UPDATE jobs SET {', '.join(set_clauses)} WHERE id = %s RETURNING id;"
        values.append(job_id)

        with self.transaction() as cur:
            cur.execute(query, tuple(values))
            return cur.fetchone() is not None

    def list_jobs(
        self,
        model_id: Optional[Union[uuid.UUID, str]] = None,
        benchmark_id: Optional[Union[uuid.UUID, str]] = None,
        status: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        conditions = []
        params: List[Any] = []

        if model_id is not None:
            conditions.append("model_id = %s")
            params.append(_coerce_uuid(model_id))
        if benchmark_id is not None:
            conditions.append("benchmark_id = %s")
            params.append(_coerce_uuid(benchmark_id))
        if status is not None:
            conditions.append("status = %s")
            params.append(status)

        where_clause = " AND ".join(conditions) if conditions else "TRUE"
        limit_clause = f"LIMIT {limit}" if limit is not None else ""

        query = f"""
        SELECT id, model_id, benchmark_id, status, progress, metrics, config,
               started_at, completed_at, created_at, updated_at
        FROM jobs
        WHERE {where_clause}
        ORDER BY created_at DESC
        {limit_clause};
        """
        with self.transaction() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall() or []
            for r in rows:
                if isinstance(r.get("config"), str):
                    r["config"] = json.loads(r["config"])
                if isinstance(r.get("metrics"), str):
                    r["metrics"] = json.loads(r["metrics"])
                if isinstance(r.get("progress"), str):
                    r["progress"] = json.loads(r["progress"])
            return rows

    def list_latest_job_per_model_for_benchmark(self, benchmark_id: Union[uuid.UUID, str]) -> List[Dict[str, Any]]:
        benchmark_id = _coerce_uuid(benchmark_id)
        query = """
        WITH ranked AS (
            SELECT
                j.id, j.model_id, j.benchmark_id, j.status, j.progress, j.metrics, j.config,
                j.started_at, j.completed_at, j.created_at, j.updated_at,
                ROW_NUMBER() OVER (PARTITION BY j.model_id ORDER BY j.created_at DESC) AS rn
            FROM jobs j
            WHERE j.benchmark_id = %s
        )
        SELECT * FROM ranked
        WHERE rn = 1
        ORDER BY created_at DESC;
        """
        with self.transaction() as cur:
            cur.execute(query, (benchmark_id,))
            rows = cur.fetchall() or []
            for r in rows:
                if isinstance(r.get("config"), str):
                    r["config"] = json.loads(r["config"])
                if isinstance(r.get("metrics"), str):
                    r["metrics"] = json.loads(r["metrics"])
            return rows

    def get_best_job(
        self,
        model_id: Optional[Union[uuid.UUID, str]] = None,
        benchmark_id: Optional[Union[uuid.UUID, str]] = None,
        metric: str = 'accuracy',
        higher_is_better: bool = True,
    ) -> Optional[Dict[str, Any]]:
        conditions = ["status = 'completed'", "metrics IS NOT NULL"]
        params: List[Any] = []

        if model_id is not None:
            conditions.append("model_id = %s")
            params.append(_coerce_uuid(model_id))
        if benchmark_id is not None:
            conditions.append("benchmark_id = %s")
            params.append(_coerce_uuid(benchmark_id))

        where_clause = " AND ".join(conditions)
        order_dir = "DESC" if higher_is_better else "ASC"

        query = f"""
        WITH MetricValues AS (
            SELECT
                id, model_id, benchmark_id, status, config, metrics,
                started_at, completed_at, created_at, updated_at,
                CAST(metrics->>%s AS FLOAT) as metric_value
            FROM jobs
            WHERE {where_clause}
        )
        SELECT * FROM MetricValues
        WHERE metric_value IS NOT NULL
        ORDER BY metric_value {order_dir}
        LIMIT 1;
        """
        with self.transaction() as cur:
            cur.execute(query, (metric, *params))
            result = cur.fetchone()
            if result:
                if result.get('config') and isinstance(result['config'], str):
                    result['config'] = json.loads(result['config'])
                if result.get('metrics') and isinstance(result['metrics'], str):
                    result['metrics'] = json.loads(result['metrics'])
            return result

    # ------------------------------
    # ARTIFACTS (optional helper)
    # ------------------------------
    def create_artifact(
        self,
        job_id: Union[str, uuid.UUID],
        *,
        name: str,
        type: str,
        path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Upsert an artifact row (unique by job_id+name).
        """
        job_id = _coerce_uuid(job_id)
        meta_json = json.dumps(to_jsonable(metadata or {}))
        query = """
        INSERT INTO artifacts (job_id, name, type, path, metadata, created_at)
        VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
        ON CONFLICT (job_id, name)
        DO UPDATE SET path = EXCLUDED.path,
                      metadata = EXCLUDED.metadata;
        """
        with self.transaction() as cur:
            cur.execute(query, (job_id, name, type, path, meta_json))

    # ------------------------------
    # MODELS admin
    # ------------------------------
    def register_model(
        self,
        name: str,
        format: str,
        task: str,
        domain: str,
        path: str,
        metadata: Optional[Dict[str, Any]] = None,
        arch: Optional[str] = None,
    ) -> uuid.UUID:
        query = """
        INSERT INTO models (
            name, format, task, domain, path, arch, metadata, created_at, updated_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
        ) RETURNING id;
        """
        with self.transaction() as cur:
            cur.execute(
                query,
                (
                    name,
                    format,
                    task,
                    domain,
                    path,
                    arch,
                    json.dumps(to_jsonable(metadata or {})),
                ),
            )
            row = cur.fetchone()
            return row["id"]

    def get_model(self, model_id: Union[uuid.UUID, str]) -> Optional[Dict[str, Any]]:
        model_id = _coerce_uuid(model_id)
        query = """
        SELECT id, name, format, task, domain, path, arch, metadata, created_at, updated_at
        FROM models WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (model_id,))
            row = cur.fetchone()
            if row and isinstance(row.get("metadata"), str):
                row["metadata"] = json.loads(row["metadata"])
            return row

    def list_models(
        self,
        task: Optional[str] = None,
        domain: Optional[str] = None,
        format: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        conditions = []
        params: List[Any] = []

        if task is not None:
            conditions.append("task = %s")
            params.append(task)
        if domain is not None:
            conditions.append("domain = %s")
            params.append(domain)
        if format is not None:
            conditions.append("format = %s")
            params.append(format)

        where_clause = " AND ".join(conditions) if conditions else "TRUE"

        query = f"""
        SELECT id, name, format, task, domain, path, arch, metadata, created_at, updated_at
        FROM models
        WHERE {where_clause}
        ORDER BY name;
        """
        with self.transaction() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall() or []
            for r in rows:
                if isinstance(r.get("metadata"), str):
                    r["metadata"] = json.loads(r["metadata"])
            return rows

    def list_benchmarks(
        self,
        task: Optional[str] = None,
        domain: Optional[str] = None,
        dataset_kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Returns list of benchmarks with derived dataset_config/eval_config from metadata.
        (Logic preserved.)
        """
        conditions: List[str] = []
        params: List[Any] = []

        if task is not None:
            conditions.append("task = %s")
            params.append(task)
        if domain is not None:
            conditions.append("domain = %s")
            params.append(domain)
        if dataset_kind is not None:
            conditions.append("dataset_kind = %s")
            params.append(dataset_kind)

        where_clause = " AND ".join(conditions) if conditions else "TRUE"

        query = f"""
        SELECT id, name, task, domain, path, metadata, dataset_kind,
               created_at, updated_at, created_by
        FROM benchmarks
        WHERE {where_clause}
        ORDER BY name;
        """
        with self.transaction() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall() or []
            for r in rows:
                md = r.get("metadata") or {}
                if isinstance(md, str):
                    md = json.loads(md)
                r["dataset_config"] = (md or {}).get("dataset", {}) or {}
                r["eval_config"] = (md or {}).get("eval", {}) or {}
            return rows

    # Convenience
    def get_model_by_hash(self, sha256: str) -> Optional[dict]:
        with self.transaction() as cur:
            cur.execute(
                """
                SELECT id, name, task, domain, format, path, arch, metadata
                FROM public.models
                WHERE metadata->>'weights_sha256' = %s
                LIMIT 1;
                """,
                (sha256,),
            )
            row = cur.fetchone()
            return dict(row) if row else None
