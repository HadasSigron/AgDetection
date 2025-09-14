# core/models/registry.py
from __future__ import annotations
from typing import Callable, Dict, Any, Optional, Tuple, Type
from pathlib import Path

# ---- simple registry by "kind" or file-extension ----
_DETECTOR_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
_CLASSIFIER_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}

def register_detector(kind: str):
    """Decorator to register a detector loader by key (e.g., 'simulate', '.pt')."""
    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _DETECTOR_LOADERS[kind] = fn
        return fn
    return deco

def register_classifier(kind: str):
    """Decorator to register a classifier loader by key (e.g., 'simulate', '.pt', '.ts')."""
    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _CLASSIFIER_LOADERS[kind] = fn
        return fn
    return deco

def load_detector(config: Dict[str, Any]) -> Any:
    """Minimal decision: simulate? else by extension from model_path."""
    if bool(config.get("simulate", False)):
        return _DETECTOR_LOADERS["simulate"](config)

    mp = str(config.get("model_path", "")).strip()
    if not mp:
        raise RuntimeError("model_path is required unless simulate=True or predictions_json is provided.")
    ext = Path(mp).suffix.lower()
    if ext in _DETECTOR_LOADERS:
        return _DETECTOR_LOADERS[ext](config)
    raise RuntimeError(f"Unsupported detector format: {ext}. Register a loader in core.models.registry")

def load_classifier(config: Dict[str, Any]) -> Any:
    """Minimal decision: simulate? else by extension from model_path."""
    if bool(config.get("simulate", False)):
        return _CLASSIFIER_LOADERS["simulate"](config)

    mp = str(config.get("model_path", "")).strip()
    if not mp:
        raise RuntimeError("model_path is required unless simulate=True or predictions_json is provided.")
    ext = Path(mp).suffix.lower()
    if ext in _CLASSIFIER_LOADERS:
        return _CLASSIFIER_LOADERS[ext](config)
    raise RuntimeError(f"Unsupported classifier format: {ext}. Register a loader in core.models.registry")
