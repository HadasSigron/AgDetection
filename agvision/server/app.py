"""FastAPI server application with Redis/Celery queue support."""

from __future__ import annotations
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional
import traceback
import uuid
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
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

# Initialize Redis connection for caching
try:
    redis_client = redis.Redis.from_url("redis://localhost:6379/0", decode_responses=True)
    redis_client.ping()
    logger.info("Connected to Redis successfully")
except Exception as e:
    logger.warning(f"Redis connection failed: {e}. Running without cache.")
    redis_client = None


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

# Simple connection logging (no complex rate limiting needed)
logger.info("Server configured for high-concurrency multi-client support")

# In-memory storage (minimal implementation)
uploaded_models: Dict[str, Dict[str, Any]] = {}
recent_results: Dict[str, Dict[str, Any]] = {}


# --------------------------------- Endpoints ---------------------------------

@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check():
    """Enhanced health check endpoint with queue status."""
    
    # Check Redis connection
    redis_connected = False
    redis_error = None
    if redis_client:
        try:
            redis_client.ping()
            redis_connected = True
        except Exception as e:
            redis_error = str(e)
            logger.warning(f"Redis health check failed: {e}")
    
    # Check Celery workers
    celery_workers = 0
    queue_stats = {}
    celery_error = None
    
    try:
        # Get active workers with timeout
        inspect = celery_app.control.inspect(timeout=5.0)
        active_workers = inspect.active()
        celery_workers = len(active_workers) if active_workers else 0
        
        # Get queue statistics
        if redis_client and redis_connected:
            for queue_name in ["classification", "detection", "segmentation", "default"]:
                try:
                    queue_length = redis_client.llen(f"celery:{queue_name}")
                    queue_stats[queue_name] = {"pending": queue_length}
                except Exception as e:
                    queue_stats[queue_name] = {"pending": -1, "error": str(e)}
                    
    except Exception as e:
        celery_error = str(e)
        logger.warning(f"Failed to get Celery stats: {e}")
    
    # Determine overall health status
    status = "healthy"
    if not redis_connected:
        status = "degraded"
    if celery_workers == 0:
        status = "degraded" if status == "healthy" else "unhealthy"
    
    response = HealthResponse(
        status=status,
        message=f"AgVision FastAPI Server (Instance {os.getenv('SERVER_INSTANCE', 'unknown')})",
        redis_connected=redis_connected,
        celery_workers=celery_workers,
        queue_stats=queue_stats if queue_stats else None
    )
    
    # Add error details if any
    if redis_error or celery_error:
        response_dict = response.dict()
        response_dict["errors"] = {}
        if redis_error:
            response_dict["errors"]["redis"] = redis_error
        if celery_error:
            response_dict["errors"]["celery"] = celery_error
        return JSONResponse(
            status_code=503 if status == "unhealthy" else 200,
            content=response_dict
        )
    
    return response


@app.get("/health")
async def simple_health_check():
    """Simple health check for load balancer (no authentication required)."""
    try:
        # Quick Redis ping
        redis_ok = False
        if redis_client:
            redis_client.ping()
            redis_ok = True
        
        # Basic server status
        return {
            "status": "ok",
            "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
            "redis": "ok" if redis_ok else "error",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error", 
                "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@app.get("/ready")
async def readiness_check():
    """Readiness check - server ready to accept traffic."""
    try:
        # Check critical dependencies
        redis_ready = False
        if redis_client:
            redis_client.ping()
            redis_ready = True
        
        # Check if at least one worker is available
        workers_ready = False
        try:
            inspect = celery_app.control.inspect(timeout=2.0)
            active_workers = inspect.active()
            workers_ready = bool(active_workers and len(active_workers) > 0)
        except:
            pass
        
        if redis_ready and workers_ready:
            return {
                "status": "ready",
                "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
                    "redis_ready": redis_ready,
                    "workers_ready": workers_ready,
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "server_instance": os.getenv('SERVER_INSTANCE', 'unknown'),
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@app.post("/api/v1/evaluate")
async def run_evaluation(request: EvaluationRequest):
    """
    Run evaluation - supports both sync and async modes.
    
    If use_queue=True (default): Returns task_id for async processing
    If use_queue=False: Runs synchronously (for compatibility)
    """
    
    config_dict = request.config
    client_id = request.client_id or f"client_{uuid.uuid4().hex[:8]}"
    
    if request.use_queue:
        # Async mode with Celery queue
        try:
            task_type = config_dict.get("task", {}).get("type", "classification")
            
            if task_type not in TASK_REGISTRY:
                raise ValueError(f"Unsupported task type: {task_type}")
            
            # Submit task to queue
            task_id = submit_evaluation_task(task_type, config_dict, client_id)
            
            logger.info(f"Submitted async evaluation task {task_id} for client {client_id}")
            
            return AsyncEvaluationResponse(
                task_id=task_id,
                status="PENDING",
                message="Task submitted to queue successfully",
                client_id=client_id,
                estimated_time=300  # 5 minutes estimate
            )
            
        except Exception as e:
            error_msg = f"Failed to submit task: {str(e)}"
            logger.error(f"Task submission error: {error_msg}")
            
            # Fallback to sync processing if queue fails
            logger.warning("Queue submission failed, falling back to sync processing")
            request.use_queue = False
    
    if not request.use_queue:
        # Sync mode (original logic for backward compatibility)
        try:
            # Build dataset using existing adapter
            dataset = build_dataset_adapter(config_dict.get("dataset", {}))
            
            # Get appropriate runner using existing registry
            task_type = config_dict.get("task", {}).get("type", "classification")
            runner_class = get_runner(task_type)
            runner = runner_class()
            
            # Run evaluation using existing runner
            result = runner.run(
                dataset=dataset,
                cfg=config_dict,
                cancel_token=None
            )
            
            # Extract results
            if hasattr(result, 'metrics') and hasattr(result, 'artifacts'):
                metrics = result.metrics
                artifacts = result.artifacts
            elif isinstance(result, tuple) and len(result) == 2:
                metrics, artifacts = result
            else:
                # Fallback for different result formats
                metrics = getattr(result, 'metrics', result if isinstance(result, dict) else {})
                artifacts = getattr(result, 'artifacts', {})
            
            # Store result for potential retrieval
            result_id = str(uuid.uuid4())[:8]
            recent_results[result_id] = {
                "metrics": metrics,
                "artifacts": artifacts,
                "config": config_dict,
                "client_id": client_id
            }
            
            logger.info(f"Sync evaluation completed for client {client_id}")
            
            return EvaluationResponse(
                success=True,
                metrics=metrics,
                artifacts=artifacts
            )
            
        except Exception as e:
            error_msg = f"Evaluation failed: {str(e)}"
            logger.error(f"Sync evaluation error: {error_msg}")
            logger.debug(f"Full traceback: {traceback.format_exc()}")
            
            return EvaluationResponse(
                success=False,
                error=error_msg
            )


@app.get("/api/v1/tasks/{task_id}/status", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """Get status of a background task."""
    
    try:
        # Get task result from Celery
        async_result = AsyncResult(task_id, app=celery_app)
        
        # Build status response
        status_response = TaskStatusResponse(
            task_id=task_id,
            status=async_result.status,
            client_id=None,  # Will be filled from task metadata
            created_at=None,
            completed_at=None
        )
        
        if async_result.status == "PENDING":
            status_response.progress = {"message": "Task is waiting in queue"}
            
        elif async_result.status == "PROGRESS":
            # Task is running - get progress info
            if async_result.info:
                status_response.progress = async_result.info
                
        elif async_result.status == "SUCCESS":
            # Task completed successfully
            result_data = async_result.result
            status_response.result = result_data
            status_response.client_id = result_data.get("client_id")
            status_response.completed_at = datetime.utcnow().isoformat()
            
        elif async_result.status == "FAILURE":
            # Task failed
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
        raise HTTPException(
            status_code=404,
            detail=f"Task not found or error retrieving status: {str(e)}"
        )


@app.get("/api/v1/tasks/{task_id}/result")
async def get_task_result(task_id: str):
    """Get result of a completed task."""
    
    try:
        async_result = AsyncResult(task_id, app=celery_app)
        
        if async_result.status == "SUCCESS":
            return async_result.result
            
        elif async_result.status == "FAILURE":
            raise HTTPException(
                status_code=400, 
                detail=f"Task failed: {async_result.info}"
            )
            
        elif async_result.status == "PENDING":
            raise HTTPException(
                status_code=202,
                detail="Task is still pending"
            )
            
        elif async_result.status == "PROGRESS":
            raise HTTPException(
                status_code=202,
                detail="Task is still in progress"
            )
            
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Task in unexpected state: {async_result.status}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting task result for {task_id}: {e}")
        raise HTTPException(
            status_code=404,
            detail=f"Task not found: {str(e)}"
        )


@app.delete("/api/v1/tasks/{task_id}")
async def cancel_task(task_id: str):
    """Cancel a running task."""
    
    try:
        # Revoke the task
        celery_app.control.revoke(task_id, terminate=True)
        
        logger.info(f"Task {task_id} cancellation requested")
        
        return {
            "task_id": task_id,
            "status": "cancelled",
            "message": "Task cancellation requested"
        }
        
    except Exception as e:
        logger.error(f"Error cancelling task {task_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to cancel task: {str(e)}"
        )


@app.get("/api/v1/tasks")
async def list_tasks(client_id: Optional[str] = None, limit: int = 50):
    """List recent tasks, optionally filtered by client_id."""
    
    try:
        # This is a simplified implementation
        # In production, you'd want to store task metadata in a database
        
        inspect = celery_app.control.inspect()
        
        # Get active tasks
        active_tasks = []
        active = inspect.active()
        if active:
            for worker, tasks in active.items():
                for task in tasks:
                    active_tasks.append({
                        "task_id": task["id"],
                        "name": task["name"],
                        "status": "PROGRESS",
                        "worker": worker
                    })
        
        # Get scheduled tasks
        scheduled_tasks = []
        scheduled = inspect.scheduled()
        if scheduled:
            for worker, tasks in scheduled.items():
                for task in tasks:
                    scheduled_tasks.append({
                        "task_id": task["request"]["id"],
                        "name": task["request"]["name"],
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
        return {
            "active_tasks": [],
            "scheduled_tasks": [],
            "error": str(e)
        }


@app.post("/api/v1/models/upload")
async def upload_model(file: UploadFile = File(...)):
    """Upload model file."""
    
    try:
        model_id = str(uuid.uuid4())[:8]
        uploaded_models[model_id] = {
            "id": model_id,
            "filename": file.filename,
            "size": file.size,
            "content_type": file.content_type
        }
        
        return {
            "success": True,
            "model_id": model_id,
            "filename": file.filename
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/models")
async def list_models():
    """List uploaded models."""
    return {"models": list(uploaded_models.values())}


@app.get("/api/v1/results/{result_id}")
async def get_result(result_id: str):
    """Get cached result by ID."""
    
    if result_id not in recent_results:
        raise HTTPException(status_code=404, detail="Result not found")
    
    return recent_results[result_id]


@app.get("/api/v1/results")
async def list_recent_results():
    """List recent results."""
    return {"results": list(recent_results.values())}


# --------------------------------- Error Handlers ----------------------------

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"error": "Not Found", "detail": "Endpoint not found"}
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "detail": "Something went wrong"}
    )


# --------------------------------- Development Server ------------------------

if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting AgVision FastAPI Server")
    logger.info("API docs: http://localhost:8000/docs")
    logger.info("Health check: http://localhost:8000/api/v1/health")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )