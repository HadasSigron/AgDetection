# core/registry/benchmarks.py
"""PostgreSQL-based benchmark storage (metadata JSONB) with created/updated/skipped status."""
from __future__ import annotations

import json
import logging
import yaml
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Tuple

from agvision.core.config.schema import TaskType, Domain, DatasetConfig
from agvision.core.db.client import DBClient

logger = logging.getLogger(__name__)


class BenchmarkStore:
    """
    Stores benchmark definitions in the `benchmarks` table.

    Schema (relevant columns):
      benchmarks(
        id UUID, name TEXT, task task_type, domain domain_type,
        path TEXT, metadata JSONB, dataset_kind VARCHAR,
        created_at TIMESTAMPTZ, updated_at TIMESTAMPTZ, created_by UUID
      )

    We keep:
      - `path` (YAML file location)
      - `dataset_kind` (taken from dataset_config["kind"])
      - `metadata` JSONB with keys: {'dataset': <dict>, 'eval': <dict or null>}
    """

    def __init__(self, db_client: DBClient):
        self.db = db_client

    # ---------- helpers ----------
    @staticmethod
    def _equal_dict(a: Dict[str, Any] | None, b: Dict[str, Any] | None) -> bool:
        """Stable equality for nested dicts by comparing canonical JSON strings."""
        return json.dumps(a or {}, sort_keys=True) == json.dumps(b or {}, sort_keys=True)

    # ---------- CRUD ----------
    def create_benchmark(
        self,
        *,
        name: str,
        task: TaskType,
        domain: Domain,
        path: Union[str, Path],
        dataset_config: Union[DatasetConfig, Dict[str, Any]],
        eval_config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[uuid.UUID, str]:
        """
        Create or update a benchmark (upsert).

        Returns:
          (benchmark_id, action) where action ∈ {"created", "updated", "skipped"}.

        "skipped" means an identical record already exists (no DB write needed).
        """
        # Normalize dataset_config
        if isinstance(dataset_config, DatasetConfig):
            dataset_config = dataset_config.model_dump()

        dataset_kind = str(dataset_config.get("kind") or "").strip()
        if not dataset_kind:
            raise ValueError("dataset_config must include 'kind'")

        # Normalize path
        if isinstance(path, Path):
            path = path.as_posix()

        task_str = task.value if isinstance(task, TaskType) else str(task)
        domain_str = domain.value if isinstance(domain, Domain) else str(domain)

        # Check existing row for exact match → skip
        existing = self.db.get_benchmark_by_name_domain(name, domain_str)
        if existing:
            same_task = str(existing.get("task")) == task_str
            same_kind = str(existing.get("dataset_kind") or "") == dataset_kind
            same_path = str(existing.get("path") or "") == str(path)

            md = existing.get("metadata") or {}
            if not isinstance(md, dict):
                try:
                    md = json.loads(md or "{}")
                except Exception:
                    md = {}
            same_ds = self._equal_dict(md.get("dataset"), dataset_config)
            same_ev = self._equal_dict(md.get("eval"), eval_config)

            if same_task and same_kind and same_path and same_ds and same_ev:
                logger.info(f"[Benchmarks] No changes for '{name}'/{domain_str} → skipped")
                return uuid.UUID(str(existing["id"])), "skipped"

        # Upsert via DB layer (merges dataset_config/eval_config into metadata)
        bid = self.db.create_benchmark(
            name=name,
            task=task_str,
            domain=domain_str,
            path=path,
            dataset_kind=dataset_kind,
            dataset_config=dataset_config,
            eval_config=eval_config,
        )

        action = "created" if not existing else "updated"
        logger.info(f"[Benchmarks] {action}: {name} • {domain_str}/{task_str} (id={bid})")
        return uuid.UUID(bid), action

    def get_benchmark(self, benchmark_id: uuid.UUID) -> Optional[Dict[str, Any]]:
        """Return a single benchmark row enriched with dataset_config/eval_config."""
        return self.db.get_benchmark(benchmark_id)

    def list_benchmarks(
        self,
        task: Optional[TaskType] = None,
        domain: Optional[Domain] = None,
        dataset_kind: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Thin wrapper that passes normalized filters into DB layer."""
        task_str = task.value if isinstance(task, TaskType) else (task if task else None)
        domain_str = domain.value if isinstance(domain, Domain) else (domain if domain else None)
        return self.db.list_benchmarks(task=task_str, domain=domain_str, dataset_kind=dataset_kind)

    # ---------- YAML I/O ----------
    def import_from_yaml(self, yaml_path: Union[str, Path]) -> Tuple[uuid.UUID, str]:
        """
        Import a single YAML file into the DB (upsert) and return (id, action).

        action ∈ {"created", "updated", "skipped"}.
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Benchmark YAML not found: {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError("YAML must contain a dictionary at top-level")

        # Prefer the YAML's name; fallback to filename stem for legacy files.
        name = data.get("name") or data.get("benchmark_name") or yaml_path.stem

        task_str = data.get("task")
        if not task_str:
            raise ValueError("YAML must specify 'task'")
        task = TaskType(task_str)

        domain = Domain(data.get("domain", "plant_disease"))

        dataset_config = data.get("dataset")
        if not isinstance(dataset_config, dict) or "kind" not in dataset_config:
            raise ValueError("YAML must contain 'dataset' dict with a 'kind' field")

        eval_config = data.get("eval")

        return self.create_benchmark(
            name=name,
            task=task,
            domain=domain,
            path=yaml_path.as_posix(),
            dataset_config=dataset_config,
            eval_config=eval_config,
        )

    def migrate_yaml_directory(self, yaml_dir: Union[str, Path]) -> Dict[str, Any]:
        """
        Import all YAML files in a directory.

        Returns a stats dict:
        {
            "scanned": int,
            "ids": [uuid, ...],          # only for created/updated (not for skipped)
            "created": int,
            "updated": int,
            "skipped": int,
            "changed": bool,             # created+updated > 0
            "events": [                  # per-file outcome for UI logs
            {"id": "<uuid>", "action": "created|updated|skipped", "path": "<file>"},
            ...
            ]
        }
        """
        yaml_dir = Path(yaml_dir)
        if not yaml_dir.is_dir():
            raise NotADirectoryError(f"Not a directory: {yaml_dir}")

        files = list(yaml_dir.rglob("*.yaml"))
        stats: Dict[str, Any] = {
            "scanned": len(files),
            "ids": [],
            "created": 0,
            "updated": 0,
            "skipped": 0,
            "events": [],
        }

        for p in files:
            try:
                bid, action = self.import_from_yaml(p)
                stats[action] += 1
                stats["events"].append({"id": str(bid), "action": action, "path": p.as_posix()})
                if action in ("created", "updated"):
                    stats["ids"].append(bid)
            except Exception as e:
                logger.error(f"Failed to migrate {p}: {e}")

        stats["changed"] = (stats["created"] + stats["updated"]) > 0

        logger.info(
            f"[Benchmarks] migrate_yaml_directory: scanned={stats['scanned']}, "
            f"created={stats['created']}, updated={stats['updated']}, skipped={stats['skipped']}"
        )
        return stats
