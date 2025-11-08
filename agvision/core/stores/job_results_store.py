# core/stores/job_results_store.py
from __future__ import annotations
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from agvision.core.db.client import DBClient, JobStatus


class JobResultsStore:
    """PostgreSQL-backed store that operates on JOBS only."""

    def __init__(self, db_client: Optional[DBClient] = None):
        self.db = db_client or DBClient()

    # ---- Create / Update ----
    def create_job(self, model_id: str, benchmark_id: str, config: Dict[str, Any]) -> str:
        return self.db.create_job(model_id=model_id, benchmark_id=benchmark_id, config=config)

    def save_results(
        self,
        job_id: str,
        metrics: Dict[str, Any],
        artifacts_path: Optional[Union[str, Path]] = None,
        runtime_sec: Optional[float] = None,
        status: str = JobStatus.COMPLETED.value,
        error_message: Optional[str] = None,
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
    ) -> bool:
        return self.db.save_job_results(
            job_id=job_id,
            metrics=metrics,
            artifacts_path=str(artifacts_path) if artifacts_path else None,
            runtime_sec=runtime_sec,
            status=status,
            error_message=error_message,
            started_at=started_at,
            completed_at=completed_at,
        )

    def update_status(self, job_id: str, status: str, error_message: Optional[str] = None) -> bool:
        return self.db.update_job_status(job_id, status, error_message=error_message)

    # ---- Fetch ----
    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.db.get_job(job_id)

    def list_jobs(
        self,
        model_id: Optional[str] = None,
        benchmark_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return self.db.list_jobs(model_id=model_id, benchmark_id=benchmark_id, status=status, limit=limit)

    def get_latest_job(self, model_id: str, benchmark_id: str) -> Optional[Dict[str, Any]]:
        rows = self.db.list_jobs(model_id=model_id, benchmark_id=benchmark_id, status=None, limit=1)
        return rows[0] if rows else None

    def get_best_job(
        self,
        model_id: str,
        benchmark_id: str,
        metric: str,
        higher_is_better: bool = True,
    ) -> Optional[Dict[str, Any]]:
        return self.db.get_best_job(
            model_id=model_id,
            benchmark_id=benchmark_id,
            metric=metric,
            higher_is_better=higher_is_better,
        )

    # ---- Cleanup (stub; artifacts are persisted in the artifacts table) ----
    def cleanup_artifacts(self, days_to_keep: int = 30, dry_run: bool = True) -> List[Path]:
        _ = datetime.utcnow() - timedelta(days=days_to_keep)
        return []


# Backward compatibility alias (so existing imports won't break)
RunResultsStore = JobResultsStore
