# core/models/registry.py
from __future__ import annotations
from typing import Callable, Dict, Any
from pathlib import Path

# ---- simple registry by "kind" or file-extension ----
_DETECTOR_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
_CLASSIFIER_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
_SEGMENTER_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}  # NEW


# ------------------------ decorators ------------------------

def register_detector(kind: str):
    """Register a detector loader by key (e.g., 'simulate', '.pt', '.onnx')."""
    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _DETECTOR_LOADERS[kind] = fn
        return fn
    return deco

def register_classifier(kind: str):
    """Register a classifier loader by key (e.g., 'simulate', '.pt', '.ts')."""
    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _CLASSIFIER_LOADERS[kind] = fn
        return fn
    return deco

def register_segmenter(kind: str):  # NEW
    """Register a segmenter loader by key (e.g., 'simulate', '.onnx', '.engine')."""
    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _SEGMENTER_LOADERS[kind] = fn
        return fn
    return deco


# -------------------------- loaders --------------------------

def load_detector(config: Dict[str, Any]) -> Any:
    """
    Minimal decision: simulate? else by file-extension from model_path.
    Expected config:
      - simulate: bool (optional)
      - model_path: str (required unless simulate=True)
      - device/imgsz/...: optional knobs passed to the concrete loader
    """
    if bool(config.get("simulate", False)):
        return _DETECTOR_LOADERS["simulate"](config)

    mp = str(config.get("model_path", "")).strip()
    if not mp:
        raise RuntimeError("model_path is required unless simulate=True or predictions_json is provided.")
    ext = Path(mp).suffix.lower()
    if ext in _DETECTOR_LOADERS:
        return _DETECTOR_LOADERS[ext](config)
    raise RuntimeError(f"Unsupported detector format: {ext}. Register a loader via register_detector().")


def load_classifier(config: Dict[str, Any]) -> Any:
    """
    Same policy for classifiers.
    """
    if bool(config.get("simulate", False)):
        return _CLASSIFIER_LOADERS["simulate"](config)

    mp = str(config.get("model_path", "")).strip()
    if not mp:
        raise RuntimeError("model_path is required unless simulate=True or predictions_json is provided.")
    ext = Path(mp).suffix.lower()
    if ext in _CLASSIFIER_LOADERS:
        return _CLASSIFIER_LOADERS[ext](config)
    raise RuntimeError(f"Unsupported classifier format: {ext}. Register a loader via register_classifier().")


def load_segmenter(config: Dict[str, Any]) -> Any:  # NEW
    """
    Same policy for segmenters (used by SegmenterRunner).
    Expected config:
      - simulate: bool (optional)
      - model_path: str (required unless simulate=True)
      - device/imgsz/...: optional knobs passed to the concrete loader
    """
    if bool(config.get("simulate", False)):
        return _SEGMENTER_LOADERS["simulate"](config)

    mp = str(config.get("model_path", "")).strip()
    if not mp:
        raise RuntimeError("model_path is required unless simulate=True or predictions_json is provided.")
    ext = Path(mp).suffix.lower()
    if ext in _SEGMENTER_LOADERS:
        return _SEGMENTER_LOADERS[ext](config)
    raise RuntimeError(f"Unsupported segmenter format: {ext}. Register a loader via register_segmenter().")
