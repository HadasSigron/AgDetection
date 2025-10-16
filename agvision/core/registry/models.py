"""PostgreSQL-based model registry implementation."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config.schema import TaskType, Domain, ModelFormat
from core.db.client import DBClient

logger = logging.getLogger(__name__)

class ModelRegistry:
    """
    PostgreSQL-based model registry for AgVision.
    
    Handles model registration, versioning, and metadata storage.
    Links models with their weights files while keeping track of task compatibility.
    """
    def __init__(self, db_client: DBClient):
        """Initialize registry with database client."""
        self.db = db_client

    def register_model(
        self,
        name: str,
        format: ModelFormat,
        task: TaskType,
        domain: Domain,
        weights_path: Path,
        num_classes: Optional[int] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Register a new model in the registry.
        
        Args:
            name: Model name/identifier
            format: Model format (ONNX, TensorRT, etc.)
            task: Task type (classification, detection, etc.)
            domain: Application domain
            weights_path: Path to model weights file
            num_classes: Number of output classes
            config: Additional model configuration
            
        Returns:
            Model ID in the registry
        """
        # Validate weights file exists
        weights_path = Path(weights_path).resolve()
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights file not found: {weights_path}")
            
        # Register model in DB
        model_id = self.db.register_model(
            name=name,
            format=format,
            task=task,
            domain=domain,
            weights_path=str(weights_path),
            num_classes=num_classes,
            config=config,
        )
        
        logger.info(f"Registered model {name} (ID: {model_id}) for {task.value}/{domain.value}")
        return model_id

    def get_model(self, model_id: int) -> Optional[Dict[str, Any]]:
        """
        Get model details by ID.
        
        Returns None if model not found.
        """
        model = self.db.get_model(model_id)
        if model:
            # Convert paths back to Path objects
            if "weights_path" in model:
                model["weights_path"] = Path(model["weights_path"])
            return model
        return None

    def list_models(
        self,
        task: Optional[TaskType] = None,
        domain: Optional[Domain] = None,
        format: Optional[ModelFormat] = None,
    ) -> List[Dict[str, Any]]:
        """
        List models with optional filtering.
        
        Args:
            task: Filter by task type
            domain: Filter by domain
            format: Filter by model format
            
        Returns:
            List of model metadata dictionaries
        """
        models = self.db.list_models(task=task, domain=domain, format=format)
        
        # Convert paths in results
        for model in models:
            if "weights_path" in model:
                model["weights_path"] = Path(model["weights_path"])
                
        return models

    def update_model(
        self,
        model_id: int,
        weights_path: Optional[Path] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Update an existing model's weights or config.
        
        Args:
            model_id: Model ID to update
            weights_path: New weights file path (optional)
            config: New model config (optional)
            
        Returns:
            True if update successful
        """
        updates = {}
        
        if weights_path is not None:
            weights_path = Path(weights_path).resolve()
            if not weights_path.exists():
                raise FileNotFoundError(f"Model weights file not found: {weights_path}")
            updates["weights_path"] = str(weights_path)
            
        if config is not None:
            updates["config"] = config
            
        if not updates:
            return False
            
        with self.db.transaction() as conn:
            cur = conn.cursor()
            set_clauses = [f"{k} = %s" for k in updates.keys()]
            values = list(updates.values()) + [model_id]
            
            cur.execute(f"""
                UPDATE models 
                SET {', '.join(set_clauses)}, updated_at = CURRENT_TIMESTAMP
                WHERE id = %s
                RETURNING id
            """, values)
            
            return cur.fetchone() is not None

    def delete_model(self, model_id: int) -> bool:
        """
        Delete a model from the registry.
        
        Only removes DB entry, does not delete weights file.
        Returns True if model was found and deleted.
        """
        with self.db.transaction() as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM models WHERE id = %s RETURNING id", (model_id,))
            return cur.fetchone() is not None
            
    def validate_task_compatibility(
        self,
        model_id: int,
        task: TaskType,
    ) -> bool:
        """
        Check if a model is compatible with a given task.
        
        Args:
            model_id: Model to check
            task: Task to validate against
            
        Returns:
            True if model is compatible with task
        """
        model = self.get_model(model_id)
        if not model:
            return False
            
        return model["task"] == task.value