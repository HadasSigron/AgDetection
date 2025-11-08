"""FastAPI server application with Redis/Celery queue support."""

from __future__ import annotations
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional
import traceback
import uuid
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import redis
from celery.result import AsyncResult

# Import existing core components (no changes needed!)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "agvision"))
from agvision.core.config.schema import AppConfig
from agvision.core.runners.registry import get_runner
from agvision.core.datasets.factory import build_dataset_adapter
from agvision.core.logging_config import get_logger

# Import queue components
from agvision.core.queue.celery_app import celery_app
from agvision.core.queue.tasks import submit_evaluation_task, TASK_REGISTRY

# Initialize logger for server
logger = get_logger("server")

# ---------- Redis configuration (env-driven) ----------
REDIS_URL = (
    os.getenv("AGVISION_REDIS_URL")
    or os.getenv("REDIS_URL")
    or "redis://redis:6379/0"  # default inside Docker network
)

redis_client: Optional[redis.Redis] = None
redis_ok: bool = False

# --------------------------------- Schemas ----------------------------------

class EvaluationRequest(BaseModel):
    """Evaluation request schema."""
    config: Dict[str, Any]
    client_id: Optional[str] = None
    use_queue: bool = True  # Default to queue-based processing


class EvaluationResponse(BaseModel):
    """Evaluation response schema."""
    success: bool
    metrics: Optional[Dict[str, Any]] = None
    artifacts: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class AsyncEvaluationResponse(BaseModel):
    """Async evaluation response schema."""
    task_id: str
    status: str
    message: str
    client_id: Optional[str] = None
    estimated_time: Optional[int] = None  # seconds


class TaskStatusResponse(BaseModel):
    """Task status response schema."""
    task_id: str
    status: str  # PENDING, PROGRESS, SUCCESS, FAILURE, REVOKED
    progress: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    client_id: Optional[str] = None
    created_at: Optional[str] = None
    completed_at: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    message: str = "AgVision FastAPI Server"
    redis_connected: bool = True
    celery_workers: int = 0
    queue_stats: Optional[Dict[str, Any]] = None

# --------------------------------- FastAPI App -------------------------------

app = FastAPI(
    title="AgVision API",
    description="FastAPI server for AgVision evaluation system",
    version="0.1.0"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger.info("Server configured for high-concurrency multi-client support")

# In-memory storage (minimal implementation)
uploaded_models: Dict[str, Dict[str, Any]] = {}
recent_results: Dict[str, Dict[str, Any]] = {}

# ------------------------------- Lifecycle -----------------------------------

@app.on_event("startup")
async def on_startup() -> None:
    """Establish Redis connection on startup (not at import time)."""
    global redis_client, redis_ok
    try:
        redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        redis_ok = bool(redis_client.ping())
        if redis_ok:
            logger.info(f"Connected to Redis successfully ({REDIS_URL})")
        else:
            logger.warning("Redis ping returned False")
    except Exception as e:
        logger.warning(f"Redis connection failed: {e}. Running without cache.")
        redis_client = None
        redis_ok = False

# --------------------------------- Endpoints ---------------------------------

# replace the Redis part inside /api/v1/health with this
from redis import Redis

@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check(strict: int = Query(0, description="Return 503 on degraded if =1")):
    # Always re-check Redis live to avoid startup races
    try:
        r = Redis.from_url(REDIS_URL, decode_responses=True)
        redis_connected = bool(r.ping())
    except Exception as e:
        logger.warning(f"Redis health ping failed: {e}")
        redis_connected = False
    
    # Log to confirm this is the updated server code
    logger.debug("Health check called - server has config reconstruction fix")

    # Celery workers
    celery_workers = 0
    queue_stats: Dict[str, Any] = {}
    try:
        inspect = celery_app.control.inspect(timeout=3.0)
        active_workers = inspect.active() if inspect else None
        celery_workers = len(active_workers) if active_workers else 0

        if redis_connected:
            for queue_name in ["classification", "detection", "segmentation", "default"]:
                try:
                    queue_stats[queue_name] = {"pending": int(r.llen(f"celery:{queue_name}"))}
                except Exception as qe:
                    queue_stats[queue_name] = {"pending": -1, "error": str(qe)}
    except Exception as e:
        logger.warning(f"Failed to get Celery stats: {e}")

    status = "ok" if (redis_connected and celery_workers > 0) else "degraded"

    payload = HealthResponse(
        status=status,
        message=f"AgVision FastAPI Server (Instance {os.getenv('SERVER_INSTANCE', 'unknown')})",
        redis_connected=redis_connected,
        celery_workers=celery_workers,
        queue_stats=queue_stats or None
    ).dict()

    if strict and status != "ok":
        return JSONResponse(status_code=503, content=payload)
    return JSONResponse(status_code=200, content=payload)

@app.get("/health")
async def simple_health_check():
    """Very simple health (used by LB). Always 200 with a basic status."""
    try:
        ok = False
        if redis_client:
            redis_client.ping()
            ok = True
        return {
            "status": "ok",
            "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
            "redis": "ok" if ok else "error",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        # Still 200 to avoid flapping the LB; embed error in body
        return {
            "status": "degraded",
            "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

@app.get("/ready")
async def readiness_check():
    """Readiness: returns 200 with rich body; use strict=1 on /api/v1/health for 503."""
    try:
        r_ok = False
        if redis_client:
            redis_client.ping()
            r_ok = True

        w_ok = False
        try:
            inspect = celery_app.control.inspect(timeout=2.0)
            active_workers = inspect.active() if inspect else None
            w_ok = bool(active_workers and len(active_workers) > 0)
        except Exception:
            w_ok = False

        return {
            "status": "ready" if (r_ok and w_ok) else "not_ready",
            "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
            "redis_ready": r_ok,
            "workers_ready": w_ok,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "status": "error",
            "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }

@app.post("/api/v1/evaluate")
async def run_evaluation(request: EvaluationRequest):
    """
    Run evaluation - supports both sync and async modes.

    If use_queue=True (default): Returns task_id for async processing
    If use_queue=False: Runs synchronously (for compatibility)
    """
    config_dict = request.config
    client_id = request.client_id or f"client_{uuid.uuid4().hex[:8]}"
    
    logger.info(f"=== EVALUATION REQUEST RECEIVED ===")
    logger.info(f"Client ID: {client_id}")
    logger.info(f"Use queue: {request.use_queue}")
    logger.info(f"Config keys: {list(config_dict.keys())}")
    logger.info(f"Dataset type: {type(config_dict.get('dataset'))}")
    
    # DEBUG: Log model format received from client
    if "model" in config_dict and isinstance(config_dict["model"], dict):
        model_format = config_dict["model"].get("format")
        logger.info(f"[SERVER DEBUG] Received model format: {model_format!r} (type: {type(model_format).__name__})")
        logger.info(f"[SERVER DEBUG] Full model dict: {config_dict['model']}")
    else:
        logger.warning(f"[SERVER DEBUG] Model not in config or not a dict: {type(config_dict.get('model'))}")

    if request.use_queue:
        try:
            # Extract task type safely - handle both string and dict formats
            task_field = config_dict.get("task")
            if isinstance(task_field, str):
                task_type = task_field
            elif isinstance(task_field, dict):
                task_type = task_field.get("type", "classification")
            else:
                task_type = "classification"
            
            if task_type not in TASK_REGISTRY:
                raise ValueError(f"Unsupported task type: {task_type}")

            task_id = submit_evaluation_task(task_type, config_dict, client_id)
            logger.info(f"Submitted async evaluation task {task_id} for client {client_id}")
            return AsyncEvaluationResponse(
                task_id=task_id,
                status="PENDING",
                message="Task submitted to queue successfully",
                client_id=client_id,
                estimated_time=300
            )
        except Exception as e:
            logger.error(f"Task submission error: {e}")
            logger.warning("Queue submission failed, falling back to sync processing")
            request.use_queue = False

    if not request.use_queue:
        try:
            # Import config schema classes for proper reconstruction
            from agvision.core.config.schema import (
                DatasetConfig, ModelConfig, EvalConfig, TaskType, DatasetKind, ModelFormat
            )
            
            # Properly reconstruct nested Pydantic models from dict
            # The issue is that nested dicts don't auto-convert to Pydantic models
            config_copy = config_dict.copy()
            
            # Convert nested dict fields to proper Pydantic objects
            # Pydantic validators will handle Path and enum conversions
            if "dataset" in config_copy and isinstance(config_copy["dataset"], dict):
                ds_dict = config_copy["dataset"].copy()
                # Ensure 'kind' is converted to DatasetKind enum if it's a string
                if "kind" in ds_dict and isinstance(ds_dict["kind"], str):
                    ds_dict["kind"] = DatasetKind(ds_dict["kind"])
                config_copy["dataset"] = DatasetConfig(**ds_dict)
            
            if "model" in config_copy and isinstance(config_copy["model"], dict):
                model_dict = config_copy["model"].copy()
                # Debug: log the format value received
                if "format" in model_dict:
                    logger.debug(f"Received model format: {model_dict['format']!r} (type: {type(model_dict['format'])})")
                # Ensure 'format' is converted to ModelFormat enum if it's a string
                if "format" in model_dict and isinstance(model_dict["format"], str):
                    logger.debug(f"Converting format string '{model_dict['format']}' to ModelFormat enum")
                    model_dict["format"] = ModelFormat(model_dict["format"])
                config_copy["model"] = ModelConfig(**model_dict)
            
            if "eval" in config_copy and isinstance(config_copy["eval"], dict):
                config_copy["eval"] = EvalConfig(**config_copy["eval"])
            
            # Convert task string/dict to TaskType enum
            if "task" in config_copy:
                task_val = config_copy["task"]
                if isinstance(task_val, dict):
                    task_val = task_val.get("type", "classification")
                if isinstance(task_val, str):
                    config_copy["task"] = TaskType(task_val)
            
            # Now create AppConfig with properly structured nested objects
            cfg = AppConfig(**config_copy)
            
            # Build dataset using the properly structured cfg, not the dict
            dataset = build_dataset_adapter(cfg)
            
            # Extract task type from cfg
            task_type = cfg.task.value if hasattr(cfg.task, 'value') else str(cfg.task)
            runner = get_runner(task_type)  # get_runner already returns an instance

            result = runner.run(
                dataset=dataset,
                cfg=cfg,  # Pass AppConfig object with proper nested objects
                cancel_token=None
            )

            if hasattr(result, 'metrics') and hasattr(result, 'artifacts'):
                metrics = result.metrics
                artifacts = result.artifacts
            elif isinstance(result, tuple) and len(result) == 2:
                metrics, artifacts = result
            else:
                metrics = getattr(result, 'metrics', result if isinstance(result, dict) else {})
                artifacts = getattr(result, 'artifacts', {})

            result_id = str(uuid.uuid4())[:8]
            recent_results[result_id] = {
                "metrics": metrics,
                "artifacts": artifacts,
                "config": config_dict,
                "client_id": client_id
            }

            logger.info(f"Sync evaluation completed for client {client_id}")
            return EvaluationResponse(success=True, metrics=metrics, artifacts=artifacts)

        except Exception as e:
            error_details = f"Sync evaluation error: {e}"
            logger.error(error_details)
            logger.error(f"Full traceback: {traceback.format_exc()}")
            logger.error(f"Config keys received: {list(config_dict.keys())}")
            if "dataset" in config_dict:
                logger.error(f"Dataset type: {type(config_dict['dataset'])}, keys: {list(config_dict['dataset'].keys()) if isinstance(config_dict['dataset'], dict) else 'N/A'}")
            return EvaluationResponse(success=False, error=f"Evaluation failed: {str(e)}")

@app.get("/api/v1/tasks/{task_id}/status", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    try:
        async_result = AsyncResult(task_id, app=celery_app)
        status_response = TaskStatusResponse(
            task_id=task_id,
            status=async_result.status,
            client_id=None,
            created_at=None,
            completed_at=None
        )

        if async_result.status == "PENDING":
            status_response.progress = {"message": "Task is waiting in queue"}
        elif async_result.status == "PROGRESS":
            if async_result.info:
                status_response.progress = async_result.info
        elif async_result.status == "SUCCESS":
            result_data = async_result.result
            status_response.result = result_data
            if isinstance(result_data, dict):
                status_response.client_id = result_data.get("client_id")
            status_response.completed_at = datetime.utcnow().isoformat()
        elif async_result.status == "FAILURE":
            if async_result.info:
                status_response.error = str(async_result.info)
                if isinstance(async_result.info, dict):
                    status_response.error = async_result.info.get("error", str(async_result.info))
            else:
                status_response.error = "Task failed with unknown error"
        elif async_result.status == "REVOKED":
            status_response.error = "Task was cancelled"

        return status_response

    except Exception as e:
        logger.error(f"Error getting task status for {task_id}: {e}")
        raise HTTPException(status_code=404, detail=f"Task not found or error retrieving status: {str(e)}")

@app.get("/api/v1/tasks/{task_id}/result")
async def get_task_result(task_id: str):
    try:
        async_result = AsyncResult(task_id, app=celery_app)
        if async_result.status == "SUCCESS":
            return async_result.result
        elif async_result.status == "FAILURE":
            raise HTTPException(status_code=400, detail=f"Task failed: {async_result.info}")
        elif async_result.status in ("PENDING", "PROGRESS"):
            raise HTTPException(status_code=202, detail=f"Task is {async_result.status.lower()}")
        else:
            raise HTTPException(status_code=400, detail=f"Task in unexpected state: {async_result.status}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting task result for {task_id}: {e}")
        raise HTTPException(status_code=404, detail=f"Task not found: {str(e)}")

@app.delete("/api/v1/tasks/{task_id}")
async def cancel_task(task_id: str):
    try:
        celery_app.control.revoke(task_id, terminate=True)
        logger.info(f"Task {task_id} cancellation requested")
        return {"task_id": task_id, "status": "cancelled", "message": "Task cancellation requested"}
    except Exception as e:
        logger.error(f"Error cancelling task {task_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to cancel task: {str(e)}")

@app.get("/api/v1/tasks")
async def list_tasks(client_id: Optional[str] = None, limit: int = 50):
    try:
        inspect = celery_app.control.inspect(timeout=3.0)
        active_tasks = []
        scheduled_tasks = []

        active = inspect.active() if inspect else None
        if active:
            for worker, tasks in active.items():
                for task in tasks:
                    active_tasks.append({
                        "task_id": task.get("id"),
                        "name": task.get("name"),
                        "status": "PROGRESS",
                        "worker": worker
                    })

        scheduled = inspect.scheduled() if inspect else None
        if scheduled:
            for worker, tasks in scheduled.items():
                for task in tasks:
                    req = task.get("request", {})
                    scheduled_tasks.append({
                        "task_id": req.get("id"),
                        "name": req.get("name"),
                        "status": "SCHEDULED",
                        "worker": worker
                    })

        return {
            "active_tasks": active_tasks[:limit],
            "scheduled_tasks": scheduled_tasks[:limit],
            "total_active": len(active_tasks),
            "total_scheduled": len(scheduled_tasks)
        }
    except Exception as e:
        logger.error(f"Error listing tasks: {e}")
        return {"active_tasks": [], "scheduled_tasks": [], "error": str(e)}

@app.post("/api/v1/models/upload")
async def upload_model(file: UploadFile = File(...)):
    try:
        model_id = str(uuid.uuid4())[:8]
        uploaded_models[model_id] = {
            "id": model_id,
            "filename": file.filename,
            "size": file.size,
            "content_type": file.content_type
        }
        return {"success": True, "model_id": model_id, "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/models")
async def list_models():
    return {"models": list(uploaded_models.values())}

@app.get("/api/v1/results/{result_id}")
async def get_result(result_id: str):
    if result_id not in recent_results:
        raise HTTPException(status_code=404, detail="Result not found")
    return recent_results[result_id]

@app.get("/api/v1/results")
async def list_recent_results():
    return {"results": list(recent_results.values())}

# --------------------------------- Error Handlers ----------------------------

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(status_code=404, content={"error": "Not Found", "detail": "Endpoint not found"})

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(status_code=500, content={"error": "Internal Server Error", "detail": "Something went wrong"})

# --------------------------------- Development Server ------------------------

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting AgVision FastAPI Server")
    logger.info("API docs: http://localhost:8000/docs")
    logger.info("Health check: http://localhost:8000/api/v1/health")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True, log_level="info")
