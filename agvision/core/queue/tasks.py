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
        
        # Update progress: Building dataset
        progress.update(1, 4, "Building dataset...")
        
        # Build dataset using existing adapter
        dataset = build_dataset_adapter(config_dict.get("dataset", {}))
        
        # Update progress: Loading model
        progress.update(2, 4, "Loading model...")
        
        # Get appropriate runner using existing registry
        runner_class = get_runner("classification")
        runner = runner_class()
        
        # Update progress: Running evaluation
        progress.update(3, 4, "Running evaluation...")
        
        # Run evaluation using existing runner
        result = runner.run(
            dataset=dataset,
            cfg=config_dict,
            cancel_token=None  # TODO: Implement cancellation
        )
        
        # Update progress: Processing results
        progress.update(4, 4, "Processing results...")
        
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
        
        progress.update(1, 4, "Building dataset...")
        dataset = build_dataset_adapter(config_dict.get("dataset", {}))
        
        progress.update(2, 4, "Loading model...")
        runner_class = get_runner("detection")
        runner = runner_class()
        
        progress.update(3, 4, "Running evaluation...")
        result = runner.run(
            dataset=dataset,
            cfg=config_dict,
            cancel_token=None
        )
        
        progress.update(4, 4, "Processing results...")
        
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
        
        progress.update(1, 4, "Building dataset...")
        dataset = build_dataset_adapter(config_dict.get("dataset", {}))
        
        progress.update(2, 4, "Loading model...")
        runner_class = get_runner("segmentation")
        runner = runner_class()
        
        progress.update(3, 4, "Running evaluation...")
        result = runner.run(
            dataset=dataset,
            cfg=config_dict,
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
