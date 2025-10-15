"""FastAPI server application."""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import traceback
import uuid

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Import existing core components (no changes needed!)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "agvision"))
from agvision.core.config.schema import AppConfig
from agvision.core.runners.registry import get_runner
from agvision.core.datasets.factory import build_dataset_adapter
from agvision.core.logging_config import get_logger

# Initialize logger for server
logger = get_logger("server")


# --------------------------------- Schemas ----------------------------------

class EvaluationRequest(BaseModel):
    """Evaluation request schema."""
    config: Dict[str, Any]
    
    
class EvaluationResponse(BaseModel):
    """Evaluation response schema."""
    success: bool
    metrics: Optional[Dict[str, Any]] = None
    artifacts: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    message: str = "AgVision FastAPI Server"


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

# In-memory storage (minimal implementation)
uploaded_models: Dict[str, Dict[str, Any]] = {}
recent_results: Dict[str, Dict[str, Any]] = {}


# --------------------------------- Endpoints ---------------------------------

@app.get("/api/v1/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse()


@app.post("/api/v1/evaluate", response_model=EvaluationResponse)
async def run_evaluation(request: EvaluationRequest):
    """
    Run evaluation and return results.
    This is the main endpoint that replaces local execution.
    """
    
    try:
        # Parse config
        config_dict = request.config
        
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
            "config": config_dict
        }
        
        return EvaluationResponse(
            success=True,
            metrics=metrics,
            artifacts=artifacts
        )
        
    except Exception as e:
        error_msg = f"Evaluation failed: {str(e)}"
        logger.error(f"Evaluation error: {error_msg}")
        logger.debug(f"Full traceback: {traceback.format_exc()}")
        
        return EvaluationResponse(
            success=False,
            error=error_msg
        )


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
    
    logger.info("🚀 Starting AgVision FastAPI Server")
    logger.info("📍 API docs: http://localhost:8000/docs")
    logger.info("🏥 Health check: http://localhost:8000/api/v1/health")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )