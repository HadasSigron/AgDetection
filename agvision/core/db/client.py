"""
Database connection and operations module (aligned with current DB schema).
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

# NEW: safe JSON conversion for Paths/Enums/etc.
from core.utils.jsonify import to_jsonable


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
    """PostgreSQL database client for AGDetection."""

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
    # Lookups to help worker resolve IDs
    # ------------------------------
    def get_model_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        query = """
        SELECT id, name, format, task, domain, path, metadata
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
        SELECT id, name, format, task, domain, path, metadata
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

    # ------------------------------
    # RUNS (FKs are UUID, runs.id is SERIAL/INT)
    # ------------------------------
    def create_run(
        self,
        model_id: Union[str, uuid.UUID],
        benchmark_id: Union[str, uuid.UUID],
        config: Dict[str, Any],
    ) -> int:
        """
        Create a new benchmark run. Returns run id (INT).
        """
        model_id = _coerce_uuid(model_id)
        benchmark_id = _coerce_uuid(benchmark_id)

        query = """
        INSERT INTO runs (
            model_id, benchmark_id, config, status, started_at
        ) VALUES (
            %s, %s, %s, 'running', CURRENT_TIMESTAMP
        ) RETURNING id;
        """
        with self.transaction() as cur:
            cur.execute(query, (model_id, benchmark_id, json.dumps(to_jsonable(config))))
            result = cur.fetchone()
            return result['id']

    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        query = """
        SELECT
            id,
            model_id,
            benchmark_id,
            status,
            config,
            metrics,
            artifacts_path,
            error_message,
            runtime_sec,
            started_at,
            completed_at,
            created_at,
            updated_at
        FROM runs
        WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (run_id,))
            result = cur.fetchone()
            if result:
                if isinstance(result.get('config'), str):
                    result['config'] = json.loads(result['config'])
                if isinstance(result.get('metrics'), str):
                    result['metrics'] = json.loads(result['metrics'])
            return result

    def update_run_status(
        self,
        run_id: int,
        status: str,
        metrics: Optional[Dict[str, Any]] = None,
        artifacts_path: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> bool:
        """
        Update run status and optional metrics/artifacts.
        Returns True if update affected a row.
        """
        updates = {"status": status}
        if metrics is not None:
            updates["metrics"] = json.dumps(to_jsonable(metrics))
        if artifacts_path is not None:
            updates["artifacts_path"] = artifacts_path
        if error_message is not None:
            updates["error_message"] = error_message

        if status == "running":
            updates["started_at"] = "CURRENT_TIMESTAMP"
        elif status in ("completed", "failed", "cancelled"):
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

        query = f"""
        UPDATE runs 
        SET {', '.join(set_clauses)}
        WHERE id = %s
        RETURNING id;
        """
        values.append(run_id)

        with self.transaction() as cur:
            cur.execute(query, tuple(values))
            return cur.fetchone() is not None

    def list_runs(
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
        SELECT
            id,
            model_id,
            benchmark_id,
            status,
            config,
            metrics,
            artifacts_path,
            started_at,
            completed_at,
            created_at,
            updated_at
        FROM runs
        WHERE {where_clause}
        ORDER BY created_at DESC
        {limit_clause};
        """
        with self.transaction() as cur:
            cur.execute(query, tuple(params))
            results = cur.fetchall()
            for result in results:
                if isinstance(result.get('config'), str):
                    result['config'] = json.loads(result['config'])
                if isinstance(result.get('metrics'), str):
                    result['metrics'] = json.loads(result['metrics'])
            return results

    def save_run_results(
        self,
        run_id: int,
        metrics: Optional[Dict[str, Any]] = None,
        artifacts_path: Optional[str] = None,
        runtime_sec: Optional[float] = None,
        status: str = 'completed'
    ) -> bool:
        updates: Dict[str, Any] = {}
        if metrics is not None:
            updates["metrics"] = json.dumps(to_jsonable(metrics))
        if artifacts_path is not None:
            updates["artifacts_path"] = artifacts_path
        if runtime_sec is not None:
            updates["runtime_sec"] = runtime_sec

        updates["status"] = status

        if status in ("completed", "failed", "cancelled"):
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

        query = f"""
        UPDATE runs 
        SET {', '.join(set_clauses)}
        WHERE id = %s
        RETURNING id;
        """
        values.append(run_id)

        with self.transaction() as cur:
            cur.execute(query, tuple(values))
            return cur.fetchone() is not None

    def get_best_run(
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
                id,
                model_id,
                benchmark_id,
                status,
                config,
                metrics,
                artifacts_path,
                started_at,
                completed_at,
                created_at,
                updated_at,
                CAST(metrics->>%s AS FLOAT) as metric_value
            FROM runs
            WHERE {where_clause}
        )
        SELECT *
        FROM MetricValues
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

    def list_runs_for_model_and_benchmark(
        self, model_id: Union[uuid.UUID, str], benchmark_id: Union[uuid.UUID, str]
    ) -> List[Dict[str, Any]]:
        return self.list_runs(model_id=model_id, benchmark_id=benchmark_id, status=None, limit=None)

    def list_latest_run_per_model_for_benchmark(
        self, benchmark_id: Union[uuid.UUID, str]
    ) -> List[Dict[str, Any]]:
        benchmark_id = _coerce_uuid(benchmark_id)
        query = """
        WITH ranked AS (
        SELECT r.*,
               ROW_NUMBER() OVER (PARTITION BY r.model_id ORDER BY r.created_at DESC) AS rn
        FROM runs r
        WHERE r.benchmark_id = %s
        )
        SELECT *
        FROM ranked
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

    # ------------------------------
    # MODELS / BENCHMARKS misc
    # ------------------------------
    def register_model(
        self,
        name: str,
        format: str,
        task: str,
        domain: str,
        path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> uuid.UUID:
        query = """
        INSERT INTO models (
            name, format, task, domain, path, metadata, created_at, updated_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
        ) RETURNING id;
        """
        with self.transaction() as cur:
            cur.execute(
                query,
                (name, format, task, domain, path, json.dumps(to_jsonable(metadata or {})))
            )
            row = cur.fetchone()
            return row["id"]

    def get_model(self, model_id: Union[uuid.UUID, str]) -> Optional[Dict[str, Any]]:
        model_id = _coerce_uuid(model_id)
        query = """
        SELECT
            id, name, format, task, domain, path, metadata, created_at, updated_at
        FROM models
        WHERE id = %s;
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
        SELECT
            id, name, format, task, domain, path, metadata, created_at, updated_at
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

    def get_benchmark(self, benchmark_id: Union[uuid.UUID, str]) -> Optional[Dict[str, Any]]:
        benchmark_id = _coerce_uuid(benchmark_id)
        query = """
        SELECT
            id, name, task, domain, path, metadata, dataset_kind,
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

    def list_benchmarks(
        self,
        task: Optional[str] = None,
        domain: Optional[str] = None,
        dataset_kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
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
        SELECT
            id, name, task, domain, path, metadata, dataset_kind,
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


    def get_model_by_hash(self, sha256: str) -> Optional[dict]:
        with self.transaction() as cur:
            cur.execute(
                """
                SELECT id, name, task, domain, format, path, metadata
                FROM public.models
                WHERE metadata->>'weights_sha256' = %s
                LIMIT 1;
                """,
                (sha256,),
            )
            row = cur.fetchone()
            return dict(row) if row else None
