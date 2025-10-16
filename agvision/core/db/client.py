"""
Database connection and operations module.
"""
from __future__ import annotations

import os
import json
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Iterator

from psycopg2.pool import SimpleConnectionPool
from psycopg2.extras import RealDictCursor

# Optional: load .env if you use python-dotenv (uncomment if installed)
# from dotenv import load_dotenv
# load_dotenv()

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
            # ברור ומיידי - צריך לספק סיסמת DB בסביבת הריצה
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

        # Initialize database schema (creates tables if missing)
        # self._init_schema()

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
            except:
                conn.rollback()
                raise
            finally:
                cur.close()
        finally:
            conn.autocommit = True
            self.pool.putconn(conn)

    # ------------------------------
    # JOBS (higher-level) functions
    # ------------------------------
    def store_job_run(
        self,
        run_id: str,
        model_id: uuid.UUID,
        benchmark_id: uuid.UUID,
        config: Dict[str, Any],
        user_id: Optional[uuid.UUID] = None
    ) -> int:
        """
        Store a new job run atomically. If run_id exists, update `updated_at` and return existing id.
        Returns integer id.
        """
        query = """
        INSERT INTO jobs (run_id, model_id, benchmark_id, config, created_by)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (run_id) DO UPDATE SET
            updated_at = CURRENT_TIMESTAMP
        RETURNING id;
        """
        with self.transaction() as cur:
            cur.execute(query, (run_id, model_id, benchmark_id, json.dumps(config), user_id))
            result = cur.fetchone()
            return result['id']

    def update_job_progress(
        self,
        job_id: int,
        progress: JobProgress,
        metrics: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Update job progress and optional metrics.
        """
        query = """
        UPDATE jobs SET
            progress = %s,
            metrics = COALESCE(%s, metrics),
            status = %s,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(
                query,
                (
                    json.dumps(progress.to_dict()),
                    json.dumps(metrics) if metrics is not None else None,
                    JobStatus.RUNNING.value,
                    job_id
                )
            )

    def complete_job(
        self,
        job_id: int,
        metrics: Dict[str, Any],
        status: JobStatus = JobStatus.COMPLETED
    ) -> None:
        """
        Mark job as completed with final metrics.
        """
        query = """
        UPDATE jobs SET
            status = %s,
            metrics = %s,
            completed_at = CURRENT_TIMESTAMP,
            updated_at = CURRENT_TIMESTAMP
        WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (status.value, json.dumps(metrics), job_id))

    def get_latest_jobs_per_model(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get the latest job for each model with metrics.
        """
        query = """
        WITH RankedJobs AS (
            SELECT 
                j.*,
                m.name as model_name,
                b.name as benchmark_name,
                ROW_NUMBER() OVER (
                    PARTITION BY j.model_id 
                    ORDER BY j.created_at DESC
                ) as rn
            FROM jobs j
            JOIN models m ON j.model_id = m.id
            JOIN benchmarks b ON j.benchmark_id = b.id
            WHERE j.status = 'completed'
        )
        SELECT *
        FROM RankedJobs
        WHERE rn = 1
        ORDER BY created_at DESC
        LIMIT %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (limit,))
            rows = cur.fetchall()
            for r in rows:
                if r.get('metrics') and isinstance(r['metrics'], str):
                    r['metrics'] = json.loads(r['metrics'])
                if r.get('config') and isinstance(r['config'], str):
                    r['config'] = json.loads(r['config'])
            return rows

    # ------------------------------
    # RUNS functions (separate table `runs`)
    # ------------------------------
    def create_run(
        self,
        model_id: int,
        benchmark_id: int,
        config: Dict[str, Any],
    ) -> int:
        """
        Create a new benchmark run.
        Returns run id.
        """
        query = """
        INSERT INTO runs (
            model_id,
            benchmark_id,
            config,
            created_at,
            updated_at
        ) VALUES (
            %s, %s, %s,
            CURRENT_TIMESTAMP,
            CURRENT_TIMESTAMP
        ) RETURNING id;
        """
        with self.transaction() as cur:
            cur.execute(query, (model_id, benchmark_id, json.dumps(config)))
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
            updates["metrics"] = json.dumps(metrics)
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
        model_id: Optional[int] = None,
        benchmark_id: Optional[int] = None,
        status: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        conditions = []
        params: List[Any] = []

        if model_id is not None:
            conditions.append("model_id = %s")
            params.append(model_id)
        if benchmark_id is not None:
            conditions.append("benchmark_id = %s")
            params.append(benchmark_id)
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
            updates["metrics"] = json.dumps(metrics)
        if artifacts_path is not None:
            updates["artifacts_path"] = artifacts_path
        if runtime_sec is not None:
            updates["runtime_sec"] = runtime_sec

        updates["status"] = status

        if status in ("completed", "failed"):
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
        model_id: Optional[int] = None,
        benchmark_id: Optional[int] = None,
        metric: str = 'accuracy',
        higher_is_better: bool = True,
    ) -> Optional[Dict[str, Any]]:
        conditions = ["status = 'completed'", "metrics IS NOT NULL"]
        params: List[Any] = []

        if model_id is not None:
            conditions.append("model_id = %s")
            params.append(model_id)
        if benchmark_id is not None:
            conditions.append("benchmark_id = %s")
            params.append(benchmark_id)

        where_clause = " AND ".join(conditions)
        order_dir = "DESC" if higher_is_better else "ASC"

        # Safely reference metric key by ->> operator (Postgres JSON)
        # We cast to float for numeric comparison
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

    # ------------------------------
    # MODELS and BENCHMARKS
    # ------------------------------
    def register_model(
        self,
        name: str,
        format: str,
        task: str,
        domain: str,
        weights_path: str,
        num_classes: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> int:
        query = """
        INSERT INTO models (
            name,
            format,
            task,
            domain,
            weights_path,
            num_classes,
            config,
            created_at,
            updated_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s,
            CURRENT_TIMESTAMP,
            CURRENT_TIMESTAMP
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
                    weights_path,
                    num_classes,
                    json.dumps(config) if config else None,
                )
            )
            result = cur.fetchone()
            return result['id']

    def get_model(self, model_id: int) -> Optional[Dict[str, Any]]:
        query = """
        SELECT
            id,
            name,
            format,
            task,
            domain,
            weights_path,
            num_classes,
            config,
            created_at,
            updated_at
        FROM models
        WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (model_id,))
            result = cur.fetchone()
            if result:
                if result.get('config') and isinstance(result['config'], str):
                    result['config'] = json.loads(result['config'])
            return result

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
            id,
            name,
            format,
            task,
            domain,
            weights_path,
            num_classes,
            config,
            created_at,
            updated_at
        FROM models
        WHERE {where_clause}
        ORDER BY name;
        """
        with self.transaction() as cur:
            cur.execute(query, tuple(params))
            results = cur.fetchall()
            for result in results:
                if result.get('config') and isinstance(result['config'], str):
                    result['config'] = json.loads(result['config'])
            return results

    def create_benchmark(
        self,
        name: str,
        task: str,
        domain: str,
        dataset_kind: str,
        dataset_config: Dict[str, Any],
        eval_config: Optional[Dict[str, Any]] = None,
    ) -> int:
        query = """
        INSERT INTO benchmarks (
            name,
            task,
            domain,
            dataset_kind,
            metadata,
            created_at,
            updated_at
        ) VALUES (
            %s, %s, %s, %s, 
            jsonb_build_object(
                'dataset', %s,
                'eval', %s
            ),
            CURRENT_TIMESTAMP,
            CURRENT_TIMESTAMP
        ) RETURNING id;
        """
        with self.transaction() as cur:
            cur.execute(
                query,
                (
                    name,
                    task,
                    domain,
                    dataset_kind,
                    json.dumps(dataset_config),
                    json.dumps(eval_config) if eval_config else None
                )
            )
            result = cur.fetchone()
            return result['id']

    def get_benchmark(self, benchmark_id: int) -> Optional[Dict[str, Any]]:
        query = """
        SELECT
            id,
            name,
            task,
            domain,
            path,
            metadata,
            created_at,
            updated_at
        FROM benchmarks
        WHERE id = %s;
        """
        with self.transaction() as cur:
            cur.execute(query, (benchmark_id,))
            result = cur.fetchone()
            if result:
                # Extract dataset_config and eval_config from metadata
                metadata = result.get('metadata', {})
                if isinstance(metadata, str):
                    metadata = json.loads(metadata)
                result['dataset_config'] = metadata.get('dataset', {})
                result['eval_config'] = metadata.get('eval', {})
            return result

    def list_benchmarks(
        self,
        task: Optional[str] = None,
        domain: Optional[str] = None,
        dataset_kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        conditions = []
        params: List[Any] = []

        print(f"Listing benchmarks with task={task}, domain={domain}, dataset_kind={dataset_kind}")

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
            id,
            name,
            task,
            domain,
            path,
            metadata,
            created_at,
            updated_at
        FROM benchmarks
        WHERE {where_clause}
        ORDER BY name;
        """
        with self.transaction() as cur:
            cur.execute(query, tuple(params))
            results = cur.fetchall()
            for result in results:
                if result.get('dataset_config') and isinstance(result['dataset_config'], str):
                    result['dataset_config'] = json.loads(result['dataset_config'])
                if result.get('eval_config') and isinstance(result['eval_config'], str):
                    result['eval_config'] = json.loads(result['eval_config'])
            return results

    # ------------------------------
    # SCHEMA INIT (creates tables if missing)
    # ------------------------------
    def _init_schema(self) -> None:
        """Initialize database schema (creates tables & indexes if not exist)."""
        conn = self.pool.getconn()
        try:
            conn.autocommit = True
            cur = conn.cursor()
            # models
            cur.execute("""
            DO $$
            BEGIN
                CREATE TABLE IF NOT EXISTS models (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    format VARCHAR(50) NOT NULL,
                    task VARCHAR(50) NOT NULL,
                    domain VARCHAR(50) NOT NULL,
                    weights_path TEXT NOT NULL,
                    num_classes INTEGER,
                    config JSONB,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_models_task ON models(task);
                CREATE INDEX IF NOT EXISTS idx_models_domain ON models(domain);
                CREATE INDEX IF NOT EXISTS idx_models_format ON models(format);
            END $$;
            """)

            # benchmarks
            cur.execute("""
            DO $$
            BEGIN
                CREATE TABLE IF NOT EXISTS benchmarks (
                    id SERIAL PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    task VARCHAR(50) NOT NULL,
                    domain VARCHAR(50) NOT NULL,
                    dataset_kind VARCHAR(50) NOT NULL,
                    dataset_config JSONB NOT NULL,
                    eval_config JSONB,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                
                ALTER TABLE benchmarks
                    ADD COLUMN IF NOT EXISTS dataset_kind VARCHAR(50) NOT NULL DEFAULT 'unknown';


                CREATE INDEX IF NOT EXISTS idx_benchmarks_task ON benchmarks(task);
                CREATE INDEX IF NOT EXISTS idx_benchmarks_domain ON benchmarks(domain);
                CREATE INDEX IF NOT EXISTS idx_benchmarks_dataset_kind ON benchmarks(dataset_kind);
            END $$;
            """)

            # runs
            cur.execute("""
            DO $$
            BEGIN
                CREATE TABLE IF NOT EXISTS runs (
                    id SERIAL PRIMARY KEY,
                    model_id UUID NOT NULL REFERENCES models(id),
                    benchmark_id UUID NOT NULL REFERENCES benchmarks(id),
                    status VARCHAR(20) NOT NULL DEFAULT 'pending',
                    config JSONB NOT NULL,
                    metrics JSONB,
                    artifacts_path TEXT,
                    error_message TEXT,
                    runtime_sec FLOAT,
                    started_at TIMESTAMP,
                    completed_at TIMESTAMP,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT valid_status_runs CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled'))
                );

                CREATE INDEX IF NOT EXISTS idx_runs_model_id ON runs(model_id);
                CREATE INDEX IF NOT EXISTS idx_runs_benchmark_id ON runs(benchmark_id);
                CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
                CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at);
            END $$;
            """)

            # jobs (separate concept used elsewhere in code)
            cur.execute("""
            DO $$
            BEGIN
                CREATE TABLE IF NOT EXISTS jobs (
                    id SERIAL PRIMARY KEY,
                    run_id VARCHAR(255) UNIQUE NOT NULL,
                    model_id INTEGER NOT NULL REFERENCES models(id),
                    benchmark_id INTEGER NOT NULL REFERENCES benchmarks(id),
                    created_by UUID,
                    progress JSONB,
                    metrics JSONB,
                    status VARCHAR(20) NOT NULL DEFAULT 'pending',
                    config JSONB,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP,
                    CONSTRAINT valid_status_jobs CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled'))
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_model_id ON jobs(model_id);
                CREATE INDEX IF NOT EXISTS idx_jobs_benchmark_id ON jobs(benchmark_id);
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
                CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at);
            END $$;
            """)

            cur.close()
        finally:
            self.pool.putconn(conn)
