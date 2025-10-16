"""PostgreSQL-based benchmark storage implementation."""
from __future__ import annotations

import json
import logging
import yaml
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from core.config.schema import TaskType, Domain, DatasetConfig
from core.db.client import DBClient

logger = logging.getLogger(__name__)

class BenchmarkStore:
    """
    PostgreSQL-based benchmark storage for AgVision.
    
    Manages benchmark definitions, dataset configurations, and evaluation settings.
    Supports importing from YAML files and provides DB-based querying.
    """
    def __init__(self, db_client: DBClient):
        """Initialize store with database client."""
        self.db = db_client

    def create_benchmark(
        self,
        name: str,
        task: TaskType,
        domain: Domain,
        dataset_config: Union[DatasetConfig, Dict[str, Any]],
        eval_config: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Create a new benchmark definition.
        
        Args:
            name: Benchmark name/identifier
            task: Task type the benchmark is for
            domain: Domain the benchmark belongs to
            dataset_config: Dataset configuration (paths, splits, etc.)
            eval_config: Evaluation parameters (optional)
            
        Returns:
            Benchmark ID in the store
        """
        # Handle DatasetConfig input
        if isinstance(dataset_config, DatasetConfig):
            dataset_config = dataset_config.model_dump()
            
        # Extract dataset type
        dataset_kind = dataset_config.get("kind")
        if not dataset_kind:
            raise ValueError("Dataset configuration must specify 'kind'")
        
        # Create benchmark in DB
        benchmark_id = self.db.create_benchmark(
            name=name,
            task=task,
            domain=domain,
            dataset_kind=dataset_kind,
            dataset_config=dataset_config,
            eval_config=eval_config
        )
        
        logger.info(f"Created benchmark {name} (ID: {benchmark_id}) for {task.value}/{domain.value}")
        return benchmark_id

    def get_benchmark(self, benchmark_id: int) -> Optional[Dict[str, Any]]:
        """
        Get benchmark details by ID.
        
        Returns None if benchmark not found.
        """
        return self.db.get_benchmark(benchmark_id)

    def list_benchmarks(
        self,
        task: Optional[TaskType] = None,
        domain: Optional[Domain] = None,
    ) -> List[Dict[str, Any]]:
        """
        List benchmarks with optional filtering.
        
        Args:
            task: Filter by task type
            domain: Filter by domain
            
        Returns:
            List of benchmark metadata dictionaries
        """
        print(f"BenchmarkStore.list_benchmarks called with task={task} ({type(task)}), domain={domain} ({type(domain)})")
        task_str = task.value if task else None
        domain_str = domain.value if domain else None
        print(f"Converting to strings: task_str={task_str}, domain_str={domain_str}")
        result = self.db.list_benchmarks(task=task_str, domain=domain_str)
        print(f"BenchmarkStore.list_benchmarks got {len(result)} results: {result}")
        return result

    def import_from_yaml(self, yaml_path: Union[str, Path]) -> int:
        """
        Import benchmark definition from a YAML file.
        
        Args:
            yaml_path: Path to YAML file
            
        Returns:
            ID of created benchmark
            
        The YAML file should contain:
            name: str
            task: str
            domain: str (optional)
            dataset: dict
            eval: dict (optional)
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Benchmark YAML not found: {yaml_path}")
            
        # Load and validate YAML
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse YAML: {e}")
            
        if not isinstance(data, dict):
            raise ValueError("YAML must contain a dictionary")
            
        # Extract required fields
        name = data.get("name")
        if not name:
            name = yaml_path.stem  # Use filename if name not specified
            
        task_str = data.get("task")
        if not task_str:
            raise ValueError("YAML must specify 'task'")
            
        try:
            task = TaskType(task_str)
        except ValueError:
            raise ValueError(f"Invalid task type: {task_str}")
            
        # Extract optional fields with defaults
        domain_str = data.get("domain", "plant_disease")
        try:
            domain = Domain(domain_str)
        except ValueError:
            raise ValueError(f"Invalid domain: {domain_str}")
            
        dataset_config = data.get("dataset")
        if not dataset_config:
            raise ValueError("YAML must contain 'dataset' configuration")
            
        eval_config = data.get("eval")
        
        # Create benchmark
        return self.create_benchmark(
            name=name,
            task=task,
            domain=domain,
            dataset_config=dataset_config,
            eval_config=eval_config
        )

    def export_to_yaml(self, benchmark_id: int, yaml_path: Union[str, Path]) -> None:
        """
        Export benchmark definition to a YAML file.
        
        Args:
            benchmark_id: ID of benchmark to export
            yaml_path: Path where to save YAML file
        """
        benchmark = self.get_benchmark(benchmark_id)
        if not benchmark:
            raise ValueError(f"Benchmark not found: {benchmark_id}")
            
        # Construct YAML content
        data = {
            "name": benchmark["name"],
            "task": benchmark["task"],
            "domain": benchmark["domain"],
            "dataset": benchmark["dataset_config"]
        }
        
        if benchmark.get("eval_config"):
            data["eval"] = benchmark["eval_config"]
            
        # Save YAML
        yaml_path = Path(yaml_path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False)

    def migrate_yaml_directory(self, yaml_dir: Union[str, Path]) -> List[int]:
        """
        Migrate all benchmark YAML files from a directory to the database.
        
        Args:
            yaml_dir: Directory containing benchmark YAML files
            
        Returns:
            List of created benchmark IDs
        """
        yaml_dir = Path(yaml_dir)
        if not yaml_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {yaml_dir}")
            
        benchmark_ids = []
        
        # Process all YAML files
        for yaml_path in yaml_dir.rglob("*.yaml"):
            try:
                benchmark_id = self.import_from_yaml(yaml_path)
                benchmark_ids.append(benchmark_id)
                logger.info(f"Migrated benchmark from {yaml_path}")
            except Exception as e:
                logger.error(f"Failed to migrate {yaml_path}: {e}")
                
        return benchmark_ids