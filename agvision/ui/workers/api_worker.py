"""API worker - replacement for local execution."""

from __future__ import annotations
import os
import sys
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


def convert_path_to_docker(path_str: str, workspace_root: Optional[str] = None, is_relative: bool = False) -> str:
    """
    Convert Windows paths to Docker container paths.
    
    On Windows: C:\AgDetection\agvision\data\... -> /app/agvision/data/...
    On Unix: paths are typically already correct
    
    Args:
        path_str: Path string to convert
        workspace_root: Optional workspace root (defaults to C:\AgDetection on Windows)
        is_relative: If True, treat as relative path and only normalize slashes
        
    Returns:
        Docker-compatible path with forward slashes
    """
    if not path_str:
        return path_str
    
    # Convert to string if it's a Path object
    path_str = str(path_str)
    
    # If we're not on Windows, just ensure forward slashes
    if sys.platform != "win32":
        return path_str.replace("\\", "/")
    
    # Check if this is a relative path (doesn't start with drive letter or \\)
    is_absolute = (
        (len(path_str) > 2 and path_str[1:3] == ':\\') or  # C:\path
        path_str.startswith('\\\\') or  # \\network\path
        path_str.startswith('/')  # /unix/path
    )
    
    # For relative paths, just normalize slashes without making absolute
    if not is_absolute or is_relative:
        normalized = path_str.replace("\\", "/")
        logger.debug(f"Normalized relative path: {path_str} -> {normalized}")
        return normalized
    
    # On Windows, convert absolute paths to Docker mount path
    if workspace_root is None:
        # Try to detect workspace root
        workspace_root = os.getenv("WORKSPACE_ROOT")
        if not workspace_root:
            # Default assumption: C:\AgDetection
            cwd = os.getcwd()
            if "AgDetection" in cwd:
                workspace_root = cwd.split("AgDetection")[0] + "AgDetection"
            else:
                workspace_root = "C:\\AgDetection"
    
    # Normalize the workspace root (ensure forward slashes for comparison)
    workspace_root_normalized = str(Path(workspace_root).resolve()).replace("\\", "/")
    
    # Convert path to absolute and resolve it, then normalize slashes
    try:
        abs_path = str(Path(path_str).resolve()).replace("\\", "/")
    except Exception:
        # If path resolution fails, try string manipulation
        abs_path = path_str.replace("\\", "/")
    
    # For comparison, also normalize workspace_root comparison string
    workspace_root_compare = workspace_root_normalized.lower()
    abs_path_compare = abs_path.lower()
    
    # Replace Windows workspace root with Docker mount point
    if abs_path_compare.startswith(workspace_root_compare):
        # Remove workspace root and replace with /app
        relative_path = abs_path[len(workspace_root_normalized):]
        # Ensure it starts with /app (relative_path should start with /)
        if not relative_path.startswith("/"):
            relative_path = "/" + relative_path
        docker_path = "/app" + relative_path
        logger.debug(f"Converted absolute path: {path_str} -> {docker_path}")
        return docker_path
    else:
        # If path doesn't start with workspace root, just ensure forward slashes
        logger.warning(f"Path {path_str} doesn't start with workspace root {workspace_root_normalized}")
        return abs_path


def convert_config_paths_to_docker(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively convert all Path-like values in config dict to Docker paths.
    
    This modifies the config dict in-place and returns it for convenience.
    """
    # Keys that are known to contain filesystem paths
    path_keys = {
        'root', 'img_dir', 'ann_file', 'mask_dir', 'class_map',
        'weights', 'data_root', 'runs_root', 'registry_db',
        'path', 'file', 'dir', 'directory', 'folder'
    }
    
    for key, value in config_dict.items():
        if isinstance(value, dict):
            # Recursively convert nested dicts
            convert_config_paths_to_docker(value)
        elif isinstance(value, (str, Path)):
            # Convert if the key suggests it's a path, or if it looks like a filesystem path
            str_value = str(value)
            key_lower = key.lower()
            
            # Check if key indicates a path field
            is_path_key = any(pk in key_lower for pk in path_keys)
            
            # Check if value looks like a filesystem path
            # Windows: starts with drive letter (C:) or UNC (\\)
            # Unix: starts with / or contains backslashes
            looks_like_path = (
                (len(str_value) > 2 and str_value[1:3] == ':\\') or  # C:\path
                str_value.startswith('\\\\') or  # \\network\path
                (str_value.startswith('/') and not str_value.startswith('//')) or  # /unix/path (not URL)
                '\\' in str_value or  # has backslashes
                (is_path_key and '/' in str_value)  # path key with forward slashes
            )
            
            # For path keys, ALWAYS try to convert (even bare filenames like "model.onnx")
            # since they might be relative paths that need to be resolved
            if is_path_key or looks_like_path:
                config_dict[key] = convert_path_to_docker(str_value)
    
    return config_dict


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
            
            # Convert Windows paths to Docker container paths
            logger.info("Converting paths for Docker environment...")
            config_dict = convert_config_paths_to_docker(config_dict)
            
            # Debug: log the format value being sent
            model_format = config_dict.get("model", {}).get("format")
            logger.debug(f"Model format being sent to server: {model_format!r} (type: {type(model_format).__name__})")
            logger.debug(f"Full model config being sent: {config_dict.get('model')}")
            
            # Debug: log converted paths
            if "dataset" in config_dict:
                logger.info(f"Dataset paths after conversion: {config_dict['dataset']}")
            if "model" in config_dict and "weights" in config_dict["model"]:
                logger.info(f"Model weights path: {config_dict['model']['weights']}")
            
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
        
        metrics = api_result.get("metrics", {}) or {}
        artifacts = api_result.get("artifacts", {}) or {}

        # NEW: bubble up run_id / run_dir like local RunnerGateway
        run_id = (
            api_result.get("run_id")
            or artifacts.get("run_id")
            or artifacts.get("runid")
        )
        run_dir = (
            api_result.get("run_dir")
            or artifacts.get("run_dir")
            or artifacts.get("out_dir")
        )

        # Build payload in same format as original EvalWorker
        payload = {
            "task": str(getattr(getattr(cfg, "task", None), "value", getattr(cfg, "task", "Unknown"))),
            "benchmark": str(getattr(cfg, "benchmark_name", "")),
            "requested_metrics": list(getattr(getattr(cfg, "eval", None), "metrics", [])),
            "metrics": metrics,
            "artifacts": artifacts,
            "run_id": str(run_id) if run_id is not None else None,
            "run_dir": str(run_dir) if run_dir is not None else None,
            "meta": {
                "model": self._extract_model_label(cfg),
                "format": self._extract_enum_value(getattr(getattr(cfg, "model", None), "format", "")).lower(),
                "dataset": getattr(getattr(cfg, "dataset", None), "kind", ""),
                "domain": str(getattr(cfg, "domain", "")),
                "evaluation_mode": "server",  # Mark as server-based
                "arch": (api_result.get("meta") or {}).get("arch") or getattr(getattr(cfg, "model", None), "arch", None),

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
