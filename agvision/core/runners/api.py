from __future__ import annotations
from typing import Any, Dict, List, Optional, Union
from pathlib import Path

from .gateway import RunnerGateway


class RunnerAPI:
    """
    Thin facade used by the UI.
    Routes all operations to the business layer (RunnerGateway),
    so the UI has zero knowledge of DB schemas or persistence details.
    """

    def __init__(self, gateway: Optional[RunnerGateway] = None) -> None:
        self.gateway = gateway or RunnerGateway()

    # ---------------- High-level evaluation (one-shot) ----------------

    def evaluate_yaml(
        self,
        *,
        benchmark_yaml: str,
        auto_model: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        cancel_token: Any = None,
    ) -> Dict[str, Any]:
        """
        Full evaluation flow handled entirely by the business layer:
        - build config (YAML + auto_model + overrides)
        - resolve IDs
        - create job (optional)
        - build dataset + run
        - persist metrics/artifacts/status
        - return a UI-ready payload {task, benchmark, requested_metrics, metrics, artifacts, meta}
        """
        return self.gateway.evaluate_yaml(
            benchmark_yaml=benchmark_yaml,
            auto_model=auto_model or {},
            model_name=model_name,
            overrides=overrides or {},
            cancel_token=cancel_token,
        )

    # ---------------- Benchmarks ----------------

    def list_benchmarks(self, *, domain: Any = None, task: Any = None) -> List[Dict[str, Any]]:
        return self.gateway.list_benchmarks(domain=domain, task=task)

    def get_benchmark(self, benchmark_id: Union[str, int]) -> Optional[Dict[str, Any]]:
        return self.gateway.get_benchmark(benchmark_id)

    def migrate_benchmarks_dir(self, path: Union[str, Path]) -> Dict[str, Any]:
        return self.gateway.migrate_benchmarks_dir(str(path))

    # ---------------- Models ----------------

    def ensure_model_registered(
        self,
        *,
        name: str,
        format: str,
        task: str,
        domain: str,
        weights_path: Union[str, Path],
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        return self.gateway.ensure_model_registered(
            name=name,
            format=format,
            task=task,
            domain=domain,
            weights_path=str(weights_path),
            extra_metadata=extra_metadata or {},
        )

    def get_model_id_by_path(self, weights_path: Union[str, Path]) -> Optional[str]:
        return self.gateway.get_model_id_by_path(str(weights_path))

    def get_model_id_by_name(self, model_name: str) -> Optional[str]:
        return self.gateway.get_model_id_by_name(model_name)

    # ---------------- Jobs / Artifacts / Results ----------------

    def create_job(
        self,
        *,
        model_id: str,
        benchmark_id: str,
        config: Dict[str, Any],
        run_id_hint: Optional[str] = None,
    ) -> str:
        return self.gateway.create_job(
            model_id=model_id,
            benchmark_id=benchmark_id,
            config=config,
            run_id_hint=run_id_hint,
        )

    def save_job_results(self, *, job_id: str, metrics: Dict[str, Any], status: str) -> None:
        self.gateway.save_job_results(job_id=job_id, metrics=metrics, status=status)

    def update_job_status(self, job_id: str, status: str, error_message: Optional[str] = None) -> None:
        self.gateway.update_job_status(job_id, status, error_message=error_message)

    def create_artifact(
        self, job_id: str, *, name: str, type: str, path: str, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        self.gateway.create_artifact(job_id, name=name, type=type, path=path, metadata=metadata or {})

    def list_jobs(self, *, model_id: Optional[str] = None, benchmark_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.gateway.list_jobs(model_id=model_id, benchmark_id=benchmark_id)

    def list_latest_job_per_model_for_benchmark(self, benchmark_id: str) -> List[Dict[str, Any]]:
        return self.gateway.list_latest_job_per_model_for_benchmark(benchmark_id)
