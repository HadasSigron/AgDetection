"""Celery tasks for background processing."""

from __future__ import annotations

import os
import sys
import json
import traceback
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from celery import current_task
from celery.exceptions import Retry

# Add project to path for imports
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "agvision"))

from agvision.core.queue.celery_app import celery_app
from agvision.core.config.schema import AppConfig
from agvision.core.datasets.factory import build_dataset_adapter  
from agvision.core.runners.registry import get_runner
from agvision.core.logging_config import get_logger

# Initialize logger
logger = get_logger("celery_tasks")


class TaskProgress:
    """Helper class to update task progress."""
    
    def __init__(self, task_id: str):
        self.task_id = task_id
        
    def update(self, current: int, total: int, message: str = ""):
        """Update task progress."""
        if current_task:
            current_task.update_state(
                state="PROGRESS",
                meta={
                    "current": current,
                    "total": total,
                    "message": message,
                    "timestamp": datetime.utcnow().isoformat()
                }
            )


@celery_app.task(bind=True, name="agvision.core.queue.tasks.run_classification")
def run_classification_task(self, config_dict: Dict[str, Any], client_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Background task for classification evaluation.
    
    Args:
        config_dict: Configuration dictionary
        client_id: Optional client identifier
        
    Returns:
        Dict with results: {"success": bool, "metrics": dict, "artifacts": dict, "error": str}
    """
    
    task_id = self.request.id
    progress = TaskProgress(task_id)
    
    try:
        logger.info(f"Starting classification task {task_id} for client {client_id}")
        
        # Update progress: Reconstructing config
        progress.update(1, 5, "Reconstructing config...")
        from agvision.core.config.schema import (
            DatasetConfig, ModelConfig, EvalConfig, TaskType, DatasetKind, ModelFormat
        )
        
        config_copy = config_dict.copy()
        if "dataset" in config_copy and isinstance(config_copy["dataset"], dict):
            ds_dict = config_copy["dataset"].copy()
            if "kind" in ds_dict and isinstance(ds_dict["kind"], str):
                ds_dict["kind"] = DatasetKind(ds_dict["kind"])
            config_copy["dataset"] = DatasetConfig(**ds_dict)
        
        if "model" in config_copy and isinstance(config_copy["model"], dict):
            model_dict = config_copy["model"].copy()
            if "format" in model_dict and isinstance(model_dict["format"], str):
                model_dict["format"] = ModelFormat(model_dict["format"])
            config_copy["model"] = ModelConfig(**model_dict)
        
        if "eval" in config_copy and isinstance(config_copy["eval"], dict):
            config_copy["eval"] = EvalConfig(**config_copy["eval"])
        
        if "task" in config_copy:
            task_val = config_copy["task"]
            if isinstance(task_val, dict):
                task_val = task_val.get("type", "classification")
            if isinstance(task_val, str):
                config_copy["task"] = TaskType(task_val)
        
        cfg = AppConfig(**config_copy)
        
        # Update progress: Building dataset
        progress.update(2, 5, "Building dataset...")
        dataset = build_dataset_adapter(cfg)
        
        # Update progress: Loading model
        progress.update(3, 5, "Loading model...")
        runner_class = get_runner("classification")
        runner = runner_class()
        
        # Update progress: Running evaluation
        progress.update(4, 5, "Running evaluation...")
        result = runner.run(
            dataset=dataset,
            cfg=cfg,
            cancel_token=None
        )
        
        # Update progress: Processing results
        progress.update(5, 5, "Processing results...")
        
        # Extract results
        if hasattr(result, 'metrics') and hasattr(result, 'artifacts'):
            metrics = result.metrics
            artifacts = result.artifacts
        elif isinstance(result, tuple) and len(result) == 2:
            metrics, artifacts = result
        else:
            metrics = getattr(result, 'metrics', result if isinstance(result, dict) else {})
            artifacts = getattr(result, 'artifacts', {})
            
        logger.info(f"Classification task {task_id} completed successfully")
        
        return {
            "success": True,
            "metrics": metrics,
            "artifacts": artifacts,
            "client_id": client_id,
            "task_type": "classification"
        }
        
    except Exception as e:
        error_msg = f"Classification task failed: {str(e)}"
        logger.error(f"Task {task_id} error: {error_msg}")
        logger.debug(f"Full traceback: {traceback.format_exc()}")
        
        # Update task state to failure
        self.update_state(
            state="FAILURE",
            meta={
                "error": error_msg,
                "traceback": traceback.format_exc(),
                "timestamp": datetime.utcnow().isoformat()
            }
        )
        
        return {
            "success": False,
            "error": error_msg,
            "client_id": client_id,
            "task_type": "classification"
        }


@celery_app.task(bind=True, name="agvision.core.queue.tasks.run_detection")
def run_detection_task(self, config_dict: Dict[str, Any], client_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Background task for detection evaluation.
    
    Args:
        config_dict: Configuration dictionary
        client_id: Optional client identifier
        
    Returns:
        Dict with results: {"success": bool, "metrics": dict, "artifacts": dict, "error": str}
    """
    
    task_id = self.request.id
    progress = TaskProgress(task_id)
    
    try:
        logger.info(f"Starting detection task {task_id} for client {client_id}")
        
        progress.update(1, 5, "Reconstructing config...")
        from agvision.core.config.schema import (
            DatasetConfig, ModelConfig, EvalConfig, TaskType, DatasetKind, ModelFormat
        )
        
        config_copy = config_dict.copy()
        if "dataset" in config_copy and isinstance(config_copy["dataset"], dict):
            ds_dict = config_copy["dataset"].copy()
            if "kind" in ds_dict and isinstance(ds_dict["kind"], str):
                ds_dict["kind"] = DatasetKind(ds_dict["kind"])
            config_copy["dataset"] = DatasetConfig(**ds_dict)
        
        if "model" in config_copy and isinstance(config_copy["model"], dict):
            model_dict = config_copy["model"].copy()
            if "format" in model_dict and isinstance(model_dict["format"], str):
                model_dict["format"] = ModelFormat(model_dict["format"])
            config_copy["model"] = ModelConfig(**model_dict)
        
        if "eval" in config_copy and isinstance(config_copy["eval"], dict):
            config_copy["eval"] = EvalConfig(**config_copy["eval"])
        
        if "task" in config_copy:
            task_val = config_copy["task"]
            if isinstance(task_val, dict):
                task_val = task_val.get("type", "detection")
            if isinstance(task_val, str):
                config_copy["task"] = TaskType(task_val)
        
        cfg = AppConfig(**config_copy)
        
        progress.update(2, 5, "Building dataset...")
        dataset = build_dataset_adapter(cfg)
        
        progress.update(3, 5, "Loading model...")
        runner_class = get_runner("detection")
        runner = runner_class()
        
        progress.update(4, 5, "Running evaluation...")
        result = runner.run(
            dataset=dataset,
            cfg=cfg,
            cancel_token=None
        )
        
        progress.update(5, 5, "Processing results...")
        
        # Extract results (same logic as classification)
        if hasattr(result, 'metrics') and hasattr(result, 'artifacts'):
            metrics = result.metrics
            artifacts = result.artifacts
        elif isinstance(result, tuple) and len(result) == 2:
            metrics, artifacts = result
        else:
            metrics = getattr(result, 'metrics', result if isinstance(result, dict) else {})
            artifacts = getattr(result, 'artifacts', {})
            
        logger.info(f"Detection task {task_id} completed successfully")
        
        return {
            "success": True,
            "metrics": metrics,
            "artifacts": artifacts,
            "client_id": client_id,
            "task_type": "detection"
        }
        
    except Exception as e:
        error_msg = f"Detection task failed: {str(e)}"
        logger.error(f"Task {task_id} error: {error_msg}")
        logger.debug(f"Full traceback: {traceback.format_exc()}")
        
        self.update_state(
            state="FAILURE",
            meta={
                "error": error_msg,
                "traceback": traceback.format_exc(),
                "timestamp": datetime.utcnow().isoformat()
            }
        )
        
        return {
            "success": False,
            "error": error_msg,
            "client_id": client_id,
            "task_type": "detection"
        }


@celery_app.task(bind=True, name="agvision.core.queue.tasks.run_segmentation")
def run_segmentation_task(self, config_dict: Dict[str, Any], client_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Background task for segmentation evaluation.
    
    Args:
        config_dict: Configuration dictionary
        client_id: Optional client identifier
        
    Returns:
        Dict with results: {"success": bool, "metrics": dict, "artifacts": dict, "error": str}
    """
    
    task_id = self.request.id
    progress = TaskProgress(task_id)
    
    try:
        logger.info(f"Starting segmentation task {task_id} for client {client_id}")
        
        progress.update(1, 4, "Reconstructing config...")
        # Properly reconstruct AppConfig from dict
        from agvision.core.config.schema import (
            DatasetConfig, ModelConfig, EvalConfig, TaskType, DatasetKind, ModelFormat
        )
        
        config_copy = config_dict.copy()
        
        # Convert nested dicts to proper Pydantic objects
        if "dataset" in config_copy and isinstance(config_copy["dataset"], dict):
            ds_dict = config_copy["dataset"].copy()
            if "kind" in ds_dict and isinstance(ds_dict["kind"], str):
                ds_dict["kind"] = DatasetKind(ds_dict["kind"])
            config_copy["dataset"] = DatasetConfig(**ds_dict)
        
        if "model" in config_copy and isinstance(config_copy["model"], dict):
            model_dict = config_copy["model"].copy()
            if "format" in model_dict and isinstance(model_dict["format"], str):
                model_dict["format"] = ModelFormat(model_dict["format"])
            config_copy["model"] = ModelConfig(**model_dict)
        
        if "eval" in config_copy and isinstance(config_copy["eval"], dict):
            config_copy["eval"] = EvalConfig(**config_copy["eval"])
        
        if "task" in config_copy:
            task_val = config_copy["task"]
            if isinstance(task_val, dict):
                task_val = task_val.get("type", "segmentation")
            if isinstance(task_val, str):
                config_copy["task"] = TaskType(task_val)
        
        cfg = AppConfig(**config_copy)
        
        progress.update(2, 4, "Building dataset...")
        dataset = build_dataset_adapter(cfg)
        
        progress.update(3, 4, "Loading model...")
        runner_class = get_runner("segmentation")
        runner = runner_class()
        
        progress.update(4, 4, "Running evaluation...")
        result = runner.run(
            dataset=dataset,
            cfg=cfg,
            cancel_token=None
        )
        
        progress.update(4, 4, "Processing results...")
        
        # Extract results (same logic as others)
        if hasattr(result, 'metrics') and hasattr(result, 'artifacts'):
            metrics = result.metrics
            artifacts = result.artifacts
        elif isinstance(result, tuple) and len(result) == 2:
            metrics, artifacts = result
        else:
            metrics = getattr(result, 'metrics', result if isinstance(result, dict) else {})
            artifacts = getattr(result, 'artifacts', {})
            
        logger.info(f"Segmentation task {task_id} completed successfully")
        
        return {
            "success": True,
            "metrics": metrics,
            "artifacts": artifacts,
            "client_id": client_id,
            "task_type": "segmentation"
        }
        
    except Exception as e:
        error_msg = f"Segmentation task failed: {str(e)}"
        logger.error(f"Task {task_id} error: {error_msg}")
        logger.debug(f"Full traceback: {traceback.format_exc()}")
        
        self.update_state(
            state="FAILURE", 
            meta={
                "error": error_msg,
                "traceback": traceback.format_exc(),
                "timestamp": datetime.utcnow().isoformat()
            }
        )
        
        return {
            "success": False,
            "error": error_msg,
            "client_id": client_id,
            "task_type": "segmentation"
        }


# Task registry mapping
TASK_REGISTRY = {
    "classification": run_classification_task,
    "detection": run_detection_task, 
    "segmentation": run_segmentation_task,
}


def submit_evaluation_task(task_type: str, config_dict: Dict[str, Any], client_id: Optional[str] = None) -> str:
    """
    Submit an evaluation task to the appropriate queue.
    
    Args:
        task_type: Type of task ("classification", "detection", "segmentation")
        config_dict: Configuration dictionary
        client_id: Optional client identifier
        
    Returns:
        Task ID for tracking
        
    Raises:
        ValueError: If task_type is not supported
    """
    
    if task_type not in TASK_REGISTRY:
        raise ValueError(f"Unsupported task type: {task_type}")
        
    task_func = TASK_REGISTRY[task_type]
    
    # Submit task to appropriate queue
    async_result = task_func.apply_async(
        args=[config_dict, client_id],
        queue=task_type,
        routing_key=task_type
    )
    
    logger.info(f"Submitted {task_type} task {async_result.id} for client {client_id}")
    
    return async_result.id
