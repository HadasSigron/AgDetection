# core/registry/jobs.py
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from agvision.core.db.client import DBClient, JobStatus


class JobResultsStore:
    """
    Jobs-only persistence API: create/update/query on the JOBS table.
    This is the "correct" place at the registry layer (UI does not touch DBClient directly).
    """

    def __init__(self, db_client: Optional[DBClient] = None) -> None:
        self.db = db_client or DBClient()

    # ---- Create / Update ----
    def create_job(self, model_id: str, benchmark_id: str, config: Dict[str, Any]) -> str:
        return self.db.create_job(model_id=model_id, benchmark_id=benchmark_id, config=config)

    def save_results(
        self,
        job_id: str,
        *,
        metrics: Optional[Dict[str, Any]] = None,
        status: str = JobStatus.COMPLETED.value,
    ) -> bool:
        # In the JOBS table we don't have artifacts_path/runtime_sec — store only metrics + status
        return self.db.save_job_results(job_id=job_id, metrics=metrics, status=status)

    def update_status(self, job_id: str, status: str, error_message: Optional[str] = None) -> bool:
        return self.db.update_job_status(job_id, status, error_message=error_message)

    # ---- Reads ----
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
