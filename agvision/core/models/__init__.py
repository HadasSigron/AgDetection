# agvision/core/models/__init__.py
"""
Model loader registrations for agvision.

This module centralizes registration of model loader factories for:
 - detection (detectors)
 - classification (classifiers)
 - segmentation (segmenters)

Design goals:
 - Import optional backend modules inside try/except so missing optional
   dependencies won't break the whole package.
 - Explicitly register the ONNX detector loader implemented in
   core.models.onnx_detector as the loader for ".onnx" files (if available).
 - Avoid noisy prints; use logging.
 - Provide clear, minimal fallback that raises a helpful error when a
   loader is requested but its backend failed to import.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional
from pathlib import Path

log = logging.getLogger(__name__)

# Registry decorators (expected to be present in core.models.registry)
# These should be decorator factories like: register_detector(kind) -> decorator
from .registry import register_detector, register_classifier, register_segmenter  # type: ignore

# -----------------------------------------------------------------------------
# Optional backend placeholders
# -----------------------------------------------------------------------------
# Detection backends
SimulatedDetector: Optional[Callable[..., Any]] = None
YoloDetector: Optional[Callable[..., Any]] = None
_load_onnx_detector_impl: Optional[Callable[[Dict[str, Any]], Any]] = None

# Classification backends
TorchscriptClassifier: Optional[Callable[..., Any]] = None
SimulatedClassifier: Optional[Callable[..., Any]] = None
_load_onnx_classifier_impl: Optional[Callable[[Dict[str, Any]], Any]] = None

# Segmenter backends
_load_onnx_segmenter_impl: Optional[Callable[[Dict[str, Any]], Any]] = None

# -----------------------------------------------------------------------------
# Try importing optional backends (fail silently but log reasons)
# -----------------------------------------------------------------------------
try:
    from .simulate import SimulatedDetector  # provides a callable/class
    log.debug("simulate backend imported successfully.")
except Exception as exc:  # pragma: no cover - optional backend
    SimulatedDetector = None
    log.debug("simulate backend not available: %s", exc)

try:
    from .yolo import YoloDetector  # YOLO (.pt) detector wrapper
    log.debug("yolo backend imported successfully.")
except Exception as exc:  # pragma: no cover - optional backend
    YoloDetector = None
    log.debug("yolo backend not available: %s", exc)

try:
    # onnx_detector.py should expose a loader function `load_onnx_detector(cfg_dict)`.
    from .onnx_detector import load_onnx_detector as _load_onnx_detector_impl  # type: ignore
    log.debug("onnx_detector loader imported successfully.")
except Exception as exc:  # pragma: no cover - optional backend
    _load_onnx_detector_impl = None
    log.debug("onnx_detector backend not available: %s", exc)

# Classification
try:
    from .torchscript import TorchscriptClassifier, SimulatedClassifier  # type: ignore
    log.debug("torchscript classifier backend imported successfully.")
except Exception as exc:
    TorchscriptClassifier = None
    SimulatedClassifier = None
    log.debug("torchscript backend not available: %s", exc)

try:
    from .onnx_classifier import load_onnx_classifier as _load_onnx_classifier_impl  # type: ignore
    log.debug("onnx_classifier loader imported successfully.")
except Exception:
    _load_onnx_classifier_impl = None
    log.debug("onnx_classifier unavailable; skipping registration.")

# Segmenters
try:
    from .onnx_segmenter import load_onnx_segmenter as _load_onnx_segmenter_impl  # type: ignore
    log.debug("onnx_segmenter loader imported successfully.")
except Exception:
    _load_onnx_segmenter_impl = None
    log.debug("onnx_segmenter unavailable; skipping registration.")

try:
    from .grabcut_segmenter import load_grabcut_segmenter as _load_grabcut_segmenter_impl  # type: ignore
    log.debug("grabcut_segmenter loader imported successfully.")
except Exception:
    _load_grabcut_segmenter_impl = None
    log.debug("grabcut_segmenter unavailable; skipping registration.")

# -----------------------------------------------------------------------------
# Register detector loaders
# -----------------------------------------------------------------------------
# Simulated detector registration (if available)
if SimulatedDetector is not None:
    @register_detector("simulate")
    def _load_sim_detector(cfg: Dict[str, Any]):
        """Return an instance of the simulated detector backend."""
        # Keep signature (cfg) to match registry.load_detector expectations.
        return SimulatedDetector()

# YOLO .pt detector registration (if available)
if YoloDetector is not None:
    @register_detector(".pt")
    def _load_yolo_pt(cfg: Dict[str, Any]):
        """
        Create a YoloDetector from cfg.
        Expected cfg keys: model_path, conf_threshold, iou_threshold, imgsz, device, half
        """
        # Normalize inputs and apply defaults in a defensive manner
        model_path = str(cfg.get("model_path") or cfg.get("weights") or "")
        conf = float(cfg.get("conf_threshold", 0.25))
        iou = float(cfg.get("iou_threshold", 0.45))
        imgsz = int(cfg.get("imgsz", 640))
        device = cfg.get("device", None)
        half = bool(cfg.get("half", False))
        return YoloDetector(model_path, conf=conf, iou=iou, imgsz=imgsz, device=device, half=half)

# ONNX detector (.onnx)
if _load_onnx_detector_impl is not None:
    # register the loader function implemented in core.models.onnx_detector
    register_detector(".onnx")(_load_onnx_detector_impl)
else:
    # Provide a graceful fallback registration that raises a clear error
    # when someone tries to load an .onnx detector but onnx_detector isn't importable.
    @register_detector(".onnx")
    def _load_onnx_detector_missing(cfg: Dict[str, Any]):
        raise RuntimeError(
            "ONNX detector loader is not available (onnx_detector import failed). "
            "Install onnxruntime and other requirements or inspect logs for import errors."
        )

# -----------------------------------------------------------------------------
# Register classifier loaders
# -----------------------------------------------------------------------------
if SimulatedClassifier is not None:
    @register_classifier("simulate")
    def _load_sim_classifier(cfg: Dict[str, Any]):
        """
        Simulated classifier for tests / CI.
        Expected cfg keys: n_classes | num_classes
        """
        n = int(cfg.get("n_classes") or cfg.get("num_classes") or 1000)
        return SimulatedClassifier(n_classes=n)

if TorchscriptClassifier is not None:
    # Accept common PyTorch model extensions for torchscript-style loaders.
    @register_classifier(".pt")
    @register_classifier(".ts")
    @register_classifier(".pth")
    def _load_ts_classifier(cfg: Dict[str, Any]):
        model_path = str(cfg.get("model_path") or cfg.get("weights") or "")
        device = str(cfg.get("device", "cpu"))
        imgsz = int(cfg.get("imgsz", 224))
        return TorchscriptClassifier(model_path, device=device, imgsz=imgsz)

# ONNX classifier registration (if available)
if _load_onnx_classifier_impl is not None:
    register_classifier(".onnx")(_load_onnx_classifier_impl)
else:
    log.debug("onnx classifier loader not registered (not available).")

# -----------------------------------------------------------------------------
# Register segmenter loaders (optional)
# -----------------------------------------------------------------------------
if _load_onnx_segmenter_impl is not None:
    register_segmenter(".onnx")(_load_onnx_segmenter_impl)
else:
    log.debug("onnx segmenter loader not registered (not available).")

if _load_grabcut_segmenter_impl is not None:
    register_segmenter("grabcut")(_load_grabcut_segmenter_impl)
else:
    log.debug("grabcut segmenter loader not registered (not available).")

# -----------------------------------------------------------------------------
# Finalization
# -----------------------------------------------------------------------------
log.debug("Model loader registry initialized.")
__all__ = [
    "register_detector",
    "register_classifier",
    "register_segmenter",
]
