from __future__ import annotations
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from agvision.core.db.client import DBClient

logger = logging.getLogger(__name__)

class RunStatus:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class RunResultsStore:
    """Unified PostgreSQL-based store for benchmark runs, models, and benchmarks."""

    def __init__(self, db_client: Optional[DBClient] = None):
        self.db = db_client or DBClient()

    # ---- Model & Benchmark ----
    def store_model(self, model_cfg: Dict[str, Any]) -> Dict[str, Any]:
        with self.db.transaction() as cur:
            cur.execute("""
                INSERT INTO models (name, format, task, domain, weights_path, arch, num_classes, config, created_at, updated_at)
                VALUES (%(name)s, %(format)s, %(task)s, %(domain)s, %(weights_path)s, %(arch)s, %(num_classes)s, %(config)s, NOW(), NOW())
                RETURNING *
            """, model_cfg)
            return cur.fetchone()

    def store_benchmark(self, benchmark_cfg: Dict[str, Any]) -> Dict[str, Any]:
        with self.db.transaction() as cur:
            cur.execute("""
                INSERT INTO benchmarks (name, task, domain, dataset_kind, dataset_config, eval_config, created_at, updated_at)
                VALUES (%(name)s, %(task)s, %(domain)s, %(dataset_kind)s, %(dataset_config)s, %(eval_config)s, NOW(), NOW())
                RETURNING *
            """, benchmark_cfg)
            return cur.fetchone()

    # ---- Run CRUD ----
    def create_run(self, model_id: int, benchmark_id: int, config: Dict[str, Any]) -> int:
        run_id = self.db.create_run(model_id=model_id, benchmark_id=benchmark_id, config=config)
        logger.info(f"Created run {run_id} for model {model_id} on benchmark {benchmark_id}")
        return run_id

    def store_run(
        self,
        model_id: int,
        benchmark_id: int,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        artifacts_path: Optional[Union[str, Path]] = None,
        runtime_sec: Optional[float] = None,
        status: str = RunStatus.COMPLETED,
        error_message: Optional[str] = None,
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        artifacts_path_str = str(Path(artifacts_path).resolve()) if artifacts_path else None
        now = datetime.utcnow()
        started_at = started_at or now
        completed_at = completed_at or now
        with self.db.transaction() as cur:
            cur.execute("""
                INSERT INTO runs (
                    model_id, benchmark_id, status, config, metrics,
                    artifacts_path, error_message, runtime_sec,
                    started_at, completed_at, created_at, updated_at
                )
                VALUES (
                    %(model_id)s, %(benchmark_id)s, %(status)s, %(config)s, %(metrics)s,
                    %(artifacts_path)s, %(error_message)s, %(runtime_sec)s,
                    %(started_at)s, %(completed_at)s, NOW(), NOW()
                )
                RETURNING *
            """, {
                "model_id": model_id,
                "benchmark_id": benchmark_id,
                "status": status,
                "config": json.dumps(config),
                "metrics": json.dumps(metrics),
                "artifacts_path": artifacts_path_str,
                "error_message": error_message,
                "runtime_sec": runtime_sec,
                "started_at": started_at,
                "completed_at": completed_at,
            })
            run = cur.fetchone()
            if run.get("artifacts_path"):
                run["artifacts_path"] = Path(run["artifacts_path"])
            return run

    def update_status(self, run_id: int, status: str, error_message: Optional[str] = None):
        if status not in (RunStatus.PENDING, RunStatus.RUNNING, RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED):
            raise ValueError(f"Invalid status: {status}")
        self.db.update_run_status(run_id, status, error_message=error_message)
        logger.info(f"Updated run {run_id} status to {status}")

    # ---- Fetch & Compare ----
    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        run = self.db.get_run(run_id)
        if run and run.get("artifacts_path"):
            run["artifacts_path"] = Path(run["artifacts_path"])
        if run and isinstance(run.get("metrics"), str):
            run["metrics"] = json.loads(run["metrics"])
        if run and isinstance(run.get("config"), str):
            run["config"] = json.loads(run["config"])
        return run

    def list_runs(self, model_id: Optional[int] = None, benchmark_id: Optional[int] = None, status: Optional[str] = None) -> List[Dict[str, Any]]:
        runs = self.db.list_runs(model_id=model_id, benchmark_id=benchmark_id, status=status)
        for run in runs:
            if run.get("artifacts_path"):
                run["artifacts_path"] = Path(run["artifacts_path"])
            if isinstance(run.get("metrics"), str):
                run["metrics"] = json.loads(run["metrics"])
            if isinstance(run.get("config"), str):
                run["config"] = json.loads(run["config"])
        return runs

    def get_latest_run(self, model_id: int, benchmark_id: int) -> Optional[Dict[str, Any]]:
        runs = self.list_runs(model_id=model_id, benchmark_id=benchmark_id)
        return runs[0] if runs else None

    def get_best_run(self, model_id: int, benchmark_id: int, metric: str, higher_is_better: bool = True) -> Optional[Dict[str, Any]]:
        with self.db.transaction() as cur:
            order = "DESC" if higher_is_better else "ASC"
            cur.execute(f"""
                WITH metric_value AS (
                    SELECT id, (metrics->>%s)::float as value
                    FROM runs
                    WHERE model_id = %s AND benchmark_id = %s AND status = 'completed' AND metrics ? %s
                )
                SELECT r.* FROM runs r JOIN metric_value mv ON r.id = mv.id
                ORDER BY mv.value {order} LIMIT 1
            """, (metric, model_id, benchmark_id, metric))
            result = cur.fetchone()
            if not result:
                return None
            if result.get("artifacts_path"):
                result["artifacts_path"] = Path(result["artifacts_path"])
            if isinstance(result.get("metrics"), str):
                result["metrics"] = json.loads(result["metrics"])
            if isinstance(result.get("config"), str):
                result["config"] = json.loads(result["config"])
            return result

    def compare_runs(self, run_ids: List[int], metrics: Optional[List[str]] = None) -> Dict[str, Any]:
        runs = [self.get_run(rid) for rid in run_ids]
        runs = [r for r in runs if r]
        if not metrics:
            metrics = sorted({m for r in runs for m in (r.get("metrics") or {}).keys()})
        comparison = {"runs": [], "metrics": {}}
        for run in runs:
            comparison["runs"].append({
                "id": run["id"],
                "model_id": run["model_id"],
                "benchmark_id": run["benchmark_id"],
                "status": run["status"],
                "runtime_sec": run.get("runtime_sec"),
                "created_at": run["created_at"],
                "completed_at": run.get("completed_at")
            })
            for metric in metrics:
                comparison["metrics"].setdefault(metric, []).append(run.get("metrics", {}).get(metric))
        return comparison

    # ---- Cleanup ----
    def cleanup_artifacts(self, days_to_keep: int = 30, dry_run: bool = True) -> List[Path]:
        cutoff = datetime.utcnow() - timedelta(days=days_to_keep)
        with self.db.transaction() as cur:
            cur.execute("""
                SELECT artifacts_path FROM runs
                WHERE artifacts_path IS NOT NULL AND created_at < %s
            """, (cutoff,))
            results = cur.fetchall()
            to_delete = [Path(r["artifacts_path"]) for r in results if r["artifacts_path"]]
            if not dry_run:
                cur.execute("""
                    UPDATE runs SET artifacts_path = NULL
                    WHERE created_at < %s AND artifacts_path IS NOT NULL
                """, (cutoff,))
            return to_delete
