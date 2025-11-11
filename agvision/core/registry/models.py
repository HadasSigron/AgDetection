"""PostgreSQL-based model registry implementation."""
from __future__ import annotations

import json
import logging
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from agvision.core.config.schema import TaskType, Domain, ModelFormat
from agvision.core.db.client import DBClient

logger = logging.getLogger(__name__)


def _sha256(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


class ModelRegistry:
    """
    PostgreSQL-based model registry for AgVision.

    Stores model metadata (NOT the weights file itself).
    Aligns to DB schema: models(id uuid, name, task, domain, format, path, metadata jsonb, ...).
    """

    def __init__(self, db_client: DBClient):
        """Initialize registry with database client."""
        self.db = db_client

    # ----------------------------- CRUD -----------------------------

    def register_model(
        self,
        name: str,
        format: ModelFormat,
        task: TaskType,
        domain: Domain,
        weights_path: Path,
        num_classes: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
        arch: Optional[str] = None,
    ) -> str:
        """
        Register a new model in the registry.

        NOTE: Writes into columns (name, format, task, domain, path, metadata).
        Returns the model UUID (string).
        """
        weights_path = Path(weights_path).resolve()
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights file not found: {weights_path}")

        # Build metadata jsonb
        meta: Dict[str, Any] = {
            "num_classes": num_classes,
            "config": config or {},
            "weights_sha256": _sha256(weights_path),
        }
        if extra_metadata:
            meta.update(extra_metadata)

        # Insert (DB expects lowercase enum strings)
        # prefer explicit arch argument, fall back to extra_metadata['arch'] if present
        arch_val = arch or (extra_metadata or {}).get("arch")
        if arch_val is not None:
            try:
                arch_val = str(arch_val).lower()
            except Exception:
                arch_val = str(arch_val)
        model_id = self.db.register_model(
            name=name,
            format=str(format.value if hasattr(format, "value") else format).lower(),
            task=str(task.value if hasattr(task, "value") else task).lower(),
            domain=str(domain.value if hasattr(domain, "value") else domain).lower(),
            path=str(weights_path),
            metadata=meta,
            arch=arch_val,
        )

        logger.info(
            "Registered model %s (ID: %s) for %s/%s at path=%s",
            name, model_id,
            (task.value if hasattr(task, "value") else task),
            (domain.value if hasattr(domain, "value") else domain),
            weights_path,
        )
        return str(model_id)

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Get model details by UUID. Returns None if not found."""
        model = self.db.get_model(model_id)
        if not model:
            return None
        # Normalize path key to Path object
        if "path" in model and model["path"]:
            model["path"] = Path(model["path"])
        return model

    def list_models(
        self,
        task: Optional[TaskType] = None,
        domain: Optional[Domain] = None,
        format: Optional[ModelFormat] = None,
    ) -> List[Dict[str, Any]]:
        """
        List models with optional filtering.
        Filters map to lowercase strings per DB enums.
        """
        models = self.db.list_models(
            task=str(task.value if task else "") or None,
            domain=str(domain.value if domain else "") or None,
            format=str(format.value if format else "") or None,
        )
        for m in models:
            if "path" in m and m["path"]:
                m["path"] = Path(m["path"])
        return models

    def update_model(
        self,
        model_id: str,
        weights_path: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Update an existing model's path and/or metadata.
        Writes into columns: path, metadata (jsonb). There are no weights_path/config columns.
        """
        # Fetch current row to merge metadata
        row = self.db.get_model(model_id)
        if not row:
            return False

        new_path: Optional[str] = None
        if weights_path is not None:
            weights_path = Path(weights_path).resolve()
            if not weights_path.exists():
                raise FileNotFoundError(f"Model weights file not found: {weights_path}")
            new_path = str(weights_path)

        metadata = row.get("metadata") or {}
        if not isinstance(metadata, dict):
            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {}

        if config is not None:
            metadata["config"] = config
        if weights_path is not None:
            metadata["weights_sha256"] = _sha256(weights_path)
        if extra_metadata:
            metadata.update(extra_metadata)

        # Persist
        from psycopg2.extras import Json
        with self.db.transaction() as cur:
            sets = ["updated_at = CURRENT_TIMESTAMP"]
            args: List[Any] = []

            if new_path is not None:
                sets.append("path = %s")
                args.append(new_path)

            # If arch present in metadata, persist it into the dedicated column
            arch_val = (metadata or {}).get("arch")
            if arch_val is not None:
                sets.append("arch = %s")
                args.append(arch_val)

            sets.append("metadata = %s")
            args.append(Json(metadata))

            q = f"UPDATE models SET {', '.join(sets)} WHERE id = %s RETURNING id;"
            args.append(model_id)
            cur.execute(q, tuple(args))
            return cur.fetchone() is not None

    def delete_model(self, model_id: str) -> bool:
        """Delete model row (does not delete weights file)."""
        with self.db.transaction() as cur:
            cur.execute("DELETE FROM models WHERE id = %s RETURNING id;", (model_id,))
            return cur.fetchone() is not None

    # -------------------------- Validation --------------------------

    def validate_task_compatibility(self, model_id: str, task: TaskType) -> bool:
        """Return True if model.task equals the requested task."""
        model = self.get_model(model_id)
        if not model:
            return False
        return str(model.get("task", "")).lower() == str(task.value if hasattr(task, "value") else task).lower()

    # -------------------------- Convenience -------------------------

    def ensure_registered(
        self,
        *,
        name: str,
        format: ModelFormat,
        task: TaskType,
        domain: Domain,
        weights_path: Path,
        num_classes: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Idempotent registration:
        1) If an exact absolute path exists -> return its id.
        2) Else, if content hash matches an existing row -> update its path and return id.
        3) Else, create a NEW row (do NOT merge by name/domain).
        """
        abs_path = Path(weights_path).resolve()

        # 1) exact path
        row = self.db.get_model_by_path(str(abs_path))
        if row and row.get("id"):
            return str(row["id"])

        # 2) same file (by SHA256) at a different path
        file_hash = _sha256(abs_path)
        if file_hash:
            try:
                row = self.db.get_model_by_hash(file_hash)  # implement in DBClient
            except AttributeError:
                row = None
            if row and row.get("id"):
                self.update_model(
                    model_id=str(row["id"]),
                    weights_path=abs_path,
                    config=config,
                    extra_metadata=extra_metadata,
                )
                return str(row["id"])

        # 3) brand new row
        return self.register_model(
            name=name,
            format=format,
            task=task,
            domain=domain,
            weights_path=abs_path,
            num_classes=num_classes,
            config=config,
            extra_metadata=extra_metadata,
        )
