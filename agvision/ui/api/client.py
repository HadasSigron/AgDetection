"""API client for FastAPI server."""

from __future__ import annotations
import requests
import json
from typing import Dict, Any, Optional
from pathlib import Path

from agvision.core.logging_config import get_logger
logger = get_logger("api_client")


class AgVisionAPIClient:
    """API client for AgVision FastAPI server."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize API client."""
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.timeout = 30
    
    def health_check(self) -> Dict[str, Any]:
        """Check if server is alive."""
        try:
            response = self.session.get(f"{self.base_url}/api/v1/health")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise ConnectionError(f"Health check failed: {e}")
    
    def is_server_available(self) -> bool:
        """Check if server is reachable."""
        try:
            self.health_check()
            return True
        except Exception:
            return False
    
    def run_evaluation(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run evaluation on server.
        
        Args:
            config: Configuration dictionary (must be JSON-serializable)
            
        Returns:
            Dict with success, metrics, artifacts, or error
        """
        try:
            logger.debug("Sending evaluation request to server")
            # Debug: log model format being sent
            if "model" in config and "format" in config["model"]:
                logger.debug(f"Model format in config: {config['model']['format']} (type: {type(config['model']['format'])})")
            
            # Force sync mode (use_queue=False) to avoid queue complexity
            # This ensures immediate execution with proper error handling
            payload = {"config": config, "use_queue": False}
            
            # Manually serialize to JSON to ensure proper handling
            # (config should already be JSON-serializable from api_worker)
            json_payload = json.dumps(payload)
            logger.debug(f"JSON payload length: {len(json_payload)} bytes")
            
            response = self.session.post(
                f"{self.base_url}/api/v1/evaluate",
                data=json_payload,
                headers={"Content-Type": "application/json"},
                timeout=300  # 5 minutes for evaluation
            )
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            return {
                "success": False,
                "error": f"API request failed: {e}"
            }
        except Exception as e:
            logger.error(f"Unexpected API error: {e}")
            return {
                "success": False,
                "error": f"Unexpected error: {e}"
            }
    
    def upload_model(self, file_path: str) -> Dict[str, Any]:
        """Upload model file."""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                return {"success": False, "error": "File not found"}
            
            with open(file_path, 'rb') as f:
                files = {'file': (file_path.name, f, 'application/octet-stream')}
                response = self.session.post(
                    f"{self.base_url}/api/v1/models/upload",
                    files=files
                )
                response.raise_for_status()
                return response.json()
                
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def list_models(self) -> Dict[str, Any]:
        """List uploaded models."""
        try:
            response = self.session.get(f"{self.base_url}/api/v1/models")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"models": [], "error": str(e)}


def create_api_client(server_url: str = None) -> AgVisionAPIClient:
    """Create API client."""
    import os
    
    if server_url is None:
        server_url = os.getenv("AGVISION_SERVER_URL", "http://localhost:8000")
    
    return AgVisionAPIClient(server_url)
