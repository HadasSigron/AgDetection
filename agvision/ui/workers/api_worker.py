"""API worker - replacement for local execution."""

from __future__ import annotations
import os
import time
from typing import Any, Dict, Optional
from pathlib import Path
import traceback

# Qt (prefer PyQt6; allow PyQt5)
try:  # pragma: no cover
    from PyQt6.QtCore import QObject, QRunnable, pyqtSignal
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QObject, QRunnable, pyqtSignal

from agvision.ui.api.client import create_api_client
from agvision.ui.workers.eval_worker_merge import build_appconfig
from agvision.core.logging_config import get_logger

logger = get_logger("api_worker")


class APIWorkerSignals(QObject):
    """Signals for API worker - same interface as original."""
    
    # Keep the same signals as original worker for compatibility
    result = pyqtSignal(dict)    # Final result payload
    error = pyqtSignal(str)      # Error message
    message = pyqtSignal(str)    # Log message
    progress = pyqtSignal(float) # Progress (0-100)
    finished = pyqtSignal(dict)  # Completion signal


class APIWorker(QRunnable):
    """
    API worker that sends evaluation to server instead of running locally.
    
    Drop-in replacement for original EvalWorker with same interface.
    """
    
    def __init__(
        self,
        benchmark_yaml: str,
        auto_model: Optional[Dict[str, Any]] = None,
        overrides: Optional[Dict[str, Any]] = None,
        cancel_token: Any = None,
        server_url: Optional[str] = None
    ):
        """Initialize API worker with same interface as original."""
        super().__init__()
        
        self.benchmark_yaml = benchmark_yaml
        self.auto_model = auto_model or {}
        self.overrides = overrides or {}
        self.cancel_token = cancel_token
        self.server_url = server_url
        
        # Set up signals
        self.signals = APIWorkerSignals()
    
    def run(self) -> None:
        """Main execution - try API first, fallback to local if needed."""
        
        try:
            # Try API-based evaluation first
            if self._try_api_evaluation():
                return
            
            # Fallback to local evaluation if API fails
            self.signals.message.emit("API not available, falling back to local evaluation")
            self._run_local_evaluation()
            
        except Exception as e:
            error_msg = f"Evaluation failed: {str(e)}"
            logger.error(f"Worker error: {error_msg}")
            self.signals.message.emit(f"Error: {error_msg}")
            self.signals.error.emit(error_msg)
            self.signals.finished.emit({"error": error_msg})
    
    def _try_api_evaluation(self) -> bool:
        """Try to run evaluation on API server."""
        
        try:
            self.signals.message.emit("Connecting to evaluation server...")
            self.signals.progress.emit(5.0)
            
            # Create API client
            client = create_api_client(self.server_url)
            
            # Test connection
            if not client.is_server_available():
                self.signals.message.emit("Server not available")
                return False
            
            self.signals.message.emit("Connected to server")
            self.signals.progress.emit(10.0)
            
            # Build configuration using existing logic
            self.signals.message.emit("Building configuration...")
            self.signals.progress.emit(20.0)
            
            cfg = build_appconfig(
                benchmark_yaml=str(self.benchmark_yaml),
                auto_model=self.auto_model,
                overrides=self.overrides
            )
            
            # Convert AppConfig to dict for API
            # Use Pydantic's JSON mode which automatically converts enums to their values
            if hasattr(cfg, 'model_dump'):
                # Pydantic v2: use mode='json' for automatic enum/Path serialization
                config_dict = cfg.model_dump(mode='json')
            elif hasattr(cfg, 'dict'):
                # Pydantic v1: get dict and then manually convert
                config_dict = cfg.dict()
                config_dict = self._convert_to_json_serializable(config_dict)
            else:
                # Fallback: convert object to dict manually
                config_dict = {
                    key: getattr(cfg, key) 
                    for key in dir(cfg) 
                    if not key.startswith('_') and not callable(getattr(cfg, key))
                }
                config_dict = self._convert_to_json_serializable(config_dict)
            
            # Debug: log the format value being sent
            model_format = config_dict.get("model", {}).get("format")
            logger.debug(f"Model format being sent to server: {model_format!r} (type: {type(model_format).__name__})")
            logger.debug(f"Full model config being sent: {config_dict.get('model')}")
            
            # Double-check: print to console too
            print(f"[API DEBUG] Format being sent: {model_format!r} type={type(model_format).__name__}")
            print(f"[API DEBUG] Full model dict: {config_dict.get('model')}")
            
            self.signals.message.emit("Submitting evaluation to server...")
            self.signals.progress.emit(30.0)
            
            # Run evaluation on server
            result = client.run_evaluation(config_dict)
            
            if result.get("success"):
                self.signals.message.emit("Server evaluation completed!")
                self.signals.progress.emit(90.0)
                
                # Transform result to expected UI format
                payload = self._transform_api_result(result, cfg)
                
                self.signals.progress.emit(100.0)
                self.signals.result.emit(payload)
                self.signals.finished.emit(payload)
                return True
                
            else:
                error_msg = result.get("error", "Unknown server error")
                self.signals.message.emit(f"Server error: {error_msg}")
                return False
                
        except Exception as e:
            logger.warning(f"API evaluation failed: {e}")
            logger.debug(f"Server URL: {self.server_url or os.getenv('AGVISION_SERVER_URL', 'http://localhost:8000')}")
            self.signals.message.emit(f"⚠️ Cannot connect to server: {e}")
            return False
    
    def _convert_to_json_serializable(self, obj: Any) -> Any:
        """
        Recursively convert Path objects, Enums, and Pydantic models to JSON-serializable types.
        """
        from enum import Enum
        from pydantic import BaseModel
        
        if isinstance(obj, Path):
            return str(obj)
        elif isinstance(obj, Enum):
            return obj.value
        elif isinstance(obj, BaseModel):
            # Convert Pydantic model to dict and recursively process
            # Support both Pydantic v1 (dict) and v2 (model_dump)
            if hasattr(obj, 'model_dump'):
                return self._convert_to_json_serializable(obj.model_dump(mode='python'))
            else:
                return self._convert_to_json_serializable(obj.dict())
        elif isinstance(obj, dict):
            return {key: self._convert_to_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_to_json_serializable(item) for item in obj)
        else:
            return obj
    
    def _run_local_evaluation(self) -> None:
        """Fallback to local evaluation using original worker logic."""
        
        try:
            # Import and use original EvalWorker logic
            from agvision.ui.workers.eval_worker import EvalWorker
            
            # Create original worker with same parameters
            local_worker = EvalWorker(
                benchmark_yaml=self.benchmark_yaml,
                auto_model=self.auto_model,
                overrides=self.overrides,
                cancel_token=self.cancel_token
            )
            
            # Connect signals to pass through
            local_worker.signals.result.connect(self.signals.result.emit)
            local_worker.signals.error.connect(self.signals.error.emit)
            local_worker.signals.message.connect(self.signals.message.emit)
            local_worker.signals.progress.connect(self.signals.progress.emit)
            local_worker.signals.finished.connect(self.signals.finished.emit)
            
            # Run local evaluation
            local_worker.run()
            
        except Exception as e:
            error_msg = f"Local fallback failed: {e}"
            logger.error(f"Local fallback error: {error_msg}")
            self.signals.error.emit(error_msg)
            self.signals.finished.emit({"error": error_msg})
    
    def _transform_api_result(self, api_result: Dict[str, Any], cfg) -> Dict[str, Any]:
        """Transform API result to expected UI payload format."""
        
        metrics = api_result.get("metrics", {})
        artifacts = api_result.get("artifacts", {})
        
        # Build payload in same format as original EvalWorker
        payload = {
            "task": str(getattr(getattr(cfg, "task", None), "value", getattr(cfg, "task", "Unknown"))),
            "benchmark": str(getattr(cfg, "benchmark_name", "")),
            "requested_metrics": list(getattr(getattr(cfg, "eval", None), "metrics", [])),
            "metrics": metrics,
            "artifacts": artifacts,
            "meta": {
                "model": self._extract_model_label(cfg),
                "format": self._extract_enum_value(getattr(getattr(cfg, "model", None), "format", "")).lower(),
                "dataset": getattr(getattr(cfg, "dataset", None), "kind", ""),
                "domain": str(getattr(cfg, "domain", "")),
                "evaluation_mode": "server"  # Mark as server-based
            }
        }
        
        return payload
    
    def _extract_model_label(self, cfg) -> str:
        """Extract model label from configuration."""
        
        # Try to get model name
        model_name = getattr(getattr(cfg, "model", None), "name", None)
        if model_name:
            return str(model_name)
        
        # Fallback to model weights filename
        weights = getattr(getattr(cfg, "model", None), "weights", None)
        if weights:
            return Path(weights).stem
        
        return "Unknown Model"
    
    def _extract_enum_value(self, obj) -> str:
        """Extract value from enum or convert to string."""
        if hasattr(obj, "value"):
            return str(obj.value)
        return str(obj)


# Factory function for easy integration
def create_worker(
    benchmark_yaml: str,
    auto_model: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
    cancel_token: Any = None,
    force_local: bool = False,
    server_url: Optional[str] = None
) -> QRunnable:
    """
    Create appropriate worker based on settings.
    
    Args:
        benchmark_yaml: Path to benchmark YAML
        auto_model: Model configuration
        overrides: Configuration overrides
        cancel_token: Cancellation token
        force_local: If True, skip API and use local only
        server_url: Custom server URL
        
    Returns:
        Worker instance (APIWorker or original EvalWorker)
    """
    
    import os
    
    # Check if local mode is forced
    if force_local or os.getenv("AGVISION_USE_API", "auto").lower() in ("false", "0", "no", "local"):
        # Use original local worker
        from agvision.ui.workers.eval_worker import EvalWorker
        return EvalWorker(
            benchmark_yaml=benchmark_yaml,
            auto_model=auto_model,
            overrides=overrides,
            cancel_token=cancel_token
        )
    
    # Use API worker (with fallback to local)
    return APIWorker(
        benchmark_yaml=benchmark_yaml,
        auto_model=auto_model,
        overrides=overrides,
        cancel_token=cancel_token,
        server_url=server_url
    )
