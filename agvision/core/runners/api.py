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

    # ==================== Export helpers ====================

    def export_current_benchmark_to_excel(
        self,
        output_path: Union[str, Path],
        benchmark_id: str,
    ) -> None:
        """
        Export latest-per-model results for a single benchmark to Excel.

        Args:
            output_path: Path where to save the .xlsx file
            benchmark_id: Benchmark ID to export

        Raises:
            ValueError: If benchmark not found or has no data
            RuntimeError: If no Excel library is available
        """
        from agvision.core.exporters.benchmark_exporter import export_current_benchmark_to_excel

        # Fetch benchmark info and job rows
        benchmark = self.get_benchmark(benchmark_id)
        if not benchmark:
            raise ValueError(f"Benchmark not found: {benchmark_id}")

        rows = self.list_latest_job_per_model_for_benchmark(benchmark_id)
        if not rows:
            raise ValueError(f"No job data for benchmark {benchmark_id}")

        # Call exporter
        export_current_benchmark_to_excel(
            Path(output_path),
            benchmark,
            rows,
        )

    def export_all_benchmarks_in_domain_to_excel(
        self,
        output_path: Union[str, Path],
        domain: Any = None,
        task: Any = None,
    ) -> None:
        """
        Export latest-per-model results for all benchmarks in a domain+task to a single Excel file.

        Args:
            output_path: Path where to save the .xlsx file
            domain: Domain (e.g., "fruit", "plant_disease", Domain enum, or None for current)
            task: Task (e.g., "detection", TaskType enum, or None for current)

        Raises:
            ValueError: If no benchmarks found or all are empty
            RuntimeError: If no Excel library is available
        """
        from agvision.core.exporters.benchmark_exporter import export_all_benchmarks_in_domain_to_excel

        # Normalize task and domain to lowercase strings for DB query
        task_str = self._normalize_enum_value(task)
        domain_str = self._normalize_enum_value(domain)

        # Fetch all benchmarks in the domain+task
        benchmarks = self.list_benchmarks(domain=domain_str, task=task_str)
        if not benchmarks:
            raise ValueError(f"No benchmarks found for domain={domain_str}, task={task_str}")

        # Collect (benchmark, rows) pairs
        benchmarks_with_jobs: List[tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
        for bench in benchmarks:
            bench_id = bench.get("id")
            if not bench_id:
                continue
            rows = self.list_latest_job_per_model_for_benchmark(bench_id)
            if rows:
                benchmarks_with_jobs.append((bench, rows))

        if not benchmarks_with_jobs:
            raise ValueError(f"No job data for any benchmark in domain={domain_str}, task={task_str}")

        # Call exporter
        export_all_benchmarks_in_domain_to_excel(
            Path(output_path),
            benchmarks_with_jobs,
        )

    @staticmethod
    def _normalize_enum_value(value: Any) -> str:
        """
        Convert enum or string value to lowercase database format.
        Handles UI display names (e.g., "Plant Disease" -> "plant_disease").
        """
        if value is None:
            return None
        
        # UI display name to database enum value mapping
        display_to_db = {
            "Weed": "weed",
            "Plant Disease": "plant_disease",
            "Fruit": "fruit",
            "Low-altitude Drone Imagery": "uav",
            # Also handle abbreviated forms (P1, P2, P3, P4)
            "P1": "weed",
            "P2": "plant_disease",
            "P3": "fruit",
            "P4": "uav",
            # Handle task display names
            "Classification": "classification",
            "Detection": "detection",
            "Segmentation": "segmentation",
        }
        
        # If it has a .value attribute (enum), use that
        if hasattr(value, "value"):
            return str(value.value).lower()
        
        # Convert to string
        val_str = str(value).strip()
        
        # Check if it's a display name that needs mapping
        if val_str in display_to_db:
            return display_to_db[val_str]
        
        # Otherwise lowercase and replace spaces with underscores
        return val_str.lower().replace(" ", "_")
