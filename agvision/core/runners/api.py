from __future__ import annotations
from typing import Any, Dict, Optional, List, Union
from pathlib import Path
from agvision.core.runners.gateway import RunnerGateway


class RunnerAPI:
    """UI-facing facade; delegates to RunnerGateway."""

    def __init__(self, gw: Optional[RunnerGateway] = None, log_callback: Optional[Any] = None) -> None:
        self.gw = gw or RunnerGateway()
        self.log_callback = log_callback

    def evaluate_yaml(self, *, benchmark_yaml: str, auto_model: Dict[str, Any],
                      model_name: Optional[str], overrides: Dict[str, Any], cancel_token: Any = None) -> Dict[str, Any]:
        return self.gw.evaluate_yaml(
            benchmark_yaml=benchmark_yaml, auto_model=auto_model, model_name=model_name,
            overrides=overrides, cancel_token=cancel_token, log_callback=self.log_callback
        )

    def list_benchmarks(self, *, domain: Any = None, task: Any = None) -> List[Dict[str, Any]]:
        return self.gw.list_benchmarks(domain=domain, task=task)

    def migrate_benchmarks_dir(self, path: Union[str, 'Path']) -> Dict[str, Any]:
        return self.gw.migrate_benchmarks_dir(path)

    def get_benchmark(self, benchmark_id: Union[str, int]) -> Optional[Dict[str, Any]]:
        return self.gw.get_benchmark(benchmark_id)

    def ensure_model_registered(self, *, name: str, format: str, task: str, domain: str,
                                weights_path: str, extra_metadata: Optional[Dict[str, Any]] = None,
                                arch: Optional[str] = None) -> str:
        return self.gw.ensure_model_registered(
            name=name, format=format, task=task, domain=domain,
            weights_path=weights_path, extra_metadata=extra_metadata or {}, arch=arch
        )

    def get_model_id_by_path(self, weights_path: str) -> Optional[str]:
        return self.gw.get_model_id_by_path(weights_path)

    def get_model_id_by_name(self, model_name: str) -> Optional[str]:
        return self.gw.get_model_id_by_name(model_name)

    def list_jobs(self, *, model_id: Optional[str] = None, benchmark_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.gw.list_jobs(model_id=model_id, benchmark_id=benchmark_id)

    def list_latest_job_per_model_for_benchmark(self, benchmark_id: str) -> List[Dict[str, Any]]:
        return self.gw.list_latest_job_per_model_for_benchmark(benchmark_id)
