"""PostgreSQL-based benchmark storage implementation (metadata JSONB)."""
from __future__ import annotations

import json
import logging
import yaml
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from core.config.schema import TaskType, Domain, DatasetConfig
from core.db.client import DBClient

logger = logging.getLogger(__name__)


class BenchmarkStore:
    """
    PostgreSQL-based benchmark storage for AgVision.

    Works with the schema:
      benchmarks(id UUID, name TEXT, task task_type, domain domain_type,
                 path TEXT, metadata JSONB, dataset_kind VARCHAR, ...)

    We store:
      - path (TEXT)
      - dataset_kind (VARCHAR) from dataset_config["kind"]
      - metadata JSONB with keys: {'dataset': <dict>, 'eval': <dict or null>}
    """

    def __init__(self, db_client: DBClient):
        self.db = db_client

    # ---------- CRUD ----------
    def create_benchmark(
        self,
        name: str,
        task: TaskType,
        domain: Domain,
        path: Union[str, Path],
        dataset_config: Union[DatasetConfig, Dict[str, Any]],
        eval_config: Optional[Dict[str, Any]] = None,
    ) -> uuid.UUID:
        """
        Create/Upsert a benchmark definition (UUID id), using metadata JSONB.
        """
        # Normalize dataset_config
        if isinstance(dataset_config, DatasetConfig):
            dataset_config = dataset_config.model_dump()

        # Validate dataset kind
        dataset_kind = dataset_config.get("kind")
        if not dataset_kind:
            raise ValueError("dataset_config must include 'kind' key")

        # Normalize path to POSIX string
        if isinstance(path, Path):
            path = path.as_posix()

        # Call DB layer (task/domain as enum labels)
        benchmark_id = self.db.create_benchmark(
            name=name,
            task=task.value if isinstance(task, TaskType) else str(task),
            domain=domain.value if isinstance(domain, Domain) else str(domain),
            path=path,
            dataset_kind=str(dataset_kind),
            dataset_config=dataset_config,
            eval_config=eval_config,
        )

        logger.info(
            f"Created/updated benchmark {name} (ID: {benchmark_id}) "
            f"for {task}/{domain} kind={dataset_kind}"
        )

        
        return benchmark_id

    def get_benchmark(self, benchmark_id: uuid.UUID) -> Optional[Dict[str, Any]]:
        """
        Get benchmark details by UUID. Returns None if not found.
        """
        return self.db.get_benchmark(benchmark_id)

    def list_benchmarks(
        self,
        task: Optional[TaskType] = None,
        domain: Optional[Domain] = None,
        dataset_kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        List benchmarks with optional filtering by task/domain/dataset_kind.
        Each row contains: id, name, task, domain, path, dataset_kind,
                           metadata, dataset_config, eval_config, created_at, updated_at
        """
        task_str = task.value if isinstance(task, TaskType) else (task if task else None)
        domain_str = domain.value if isinstance(domain, Domain) else (domain if domain else None)

        return self.db.list_benchmarks(
            task=task_str,
            domain=domain_str,
            dataset_kind=dataset_kind,
        )

    # ---------- YAML I/O ----------
    def import_from_yaml(self, yaml_path: Union[str, Path]) -> uuid.UUID:
        """
        Import benchmark definition from a YAML file into DB (upsert).
        YAML schema expected:
            name: str (optional; filename used if missing)
            task: str  ('detection' | 'segmentation' | 'classification')  [required]
            domain: str ('weed' | 'plant_disease' | 'fruit' | 'uav')       [optional, default 'plant_disease']
            dataset: dict  (must include 'kind')
            eval: dict     (optional)
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Benchmark YAML not found: {yaml_path}")

        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse YAML {yaml_path}: {e}")

        if not isinstance(data, dict):
            raise ValueError("YAML must contain a dictionary at top-level")

        name = data.get("name") or yaml_path.stem

        task_str = data.get("task")
        if not task_str:
            raise ValueError("YAML must specify 'task'")
        try:
            task = TaskType(task_str)
        except ValueError:
            raise ValueError(f"Invalid task type: {task_str}")

        domain_str = data.get("domain", "plant_disease")
        try:
            domain = Domain(domain_str)
        except ValueError:
            raise ValueError(f"Invalid domain: {domain_str}")

        dataset_config = data.get("dataset")
        if not dataset_config or not isinstance(dataset_config, dict):
            raise ValueError("YAML must contain 'dataset' dict")
        if "kind" not in dataset_config:
            raise ValueError("dataset.kind is required")

        eval_config = data.get("eval")

        return self.create_benchmark(
            name=name,
            task=task,
            domain=domain,
            path=yaml_path.as_posix(),  # store YAML path in DB
            dataset_config=dataset_config,
            eval_config=eval_config,
        )

    def export_to_yaml(self, benchmark_id: uuid.UUID, yaml_path: Union[str, Path]) -> None:
        """
        Export benchmark definition to a YAML file.
        """
        benchmark = self.get_benchmark(benchmark_id)
        if not benchmark:
            raise ValueError(f"Benchmark not found: {benchmark_id}")

        data = {
            "name": benchmark["name"],
            "task": benchmark["task"],
            "domain": benchmark["domain"],
            "dataset": benchmark.get("dataset_config", {}),
        }
        if benchmark.get("eval_config"):
            data["eval"] = benchmark["eval_config"]

        yaml_path = Path(yaml_path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    def migrate_yaml_directory(self, yaml_dir: Union[str, Path]) -> List[uuid.UUID]:
        """
        Migrate all benchmark YAML files from a directory to the database.
        Returns list of created/updated benchmark UUIDs.
        """
        yaml_dir = Path(yaml_dir)
        if not yaml_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {yaml_dir}")

        benchmark_ids: List[uuid.UUID] = []
        for yaml_path in yaml_dir.rglob("*.yaml"):
            try:
                bid = self.import_from_yaml(yaml_path)
                benchmark_ids.append(bid)
                logger.info(f"Migrated benchmark from {yaml_path}")
            except Exception as e:
                logger.error(f"Failed to migrate {yaml_path}: {e}")
        return benchmark_ids
