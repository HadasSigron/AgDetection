# agvision/core/models/__init__.py
"""
Model loader registrations for agvision.

This module centralizes registration of model loader factories for:
 - detection (detectors)
 - classification (classifiers)
 - segmentation (segmenters)

Registration uses the decorators provided by core.models.registry:
  - register_detector(kind)
  - register_classifier(kind)
  - register_segmenter(kind)

Design goals:
 - Import optional backend modules inside try/except so missing optional
   dependencies won't break the whole package.
 - Explicitly register the ONNX detector loader implemented in
   core.models.onnx_detector as the loader for ".onnx" files.
 - Keep existing simulate/.pt/.ts registrations while avoiding duplicate
   decorator misuse (e.g. don't use register_detector for classifier functions).
"""

from __future__ import annotations

from typing import Any, Dict, Callable
from pathlib import Path
import logging

log = logging.getLogger(__name__)

# Registry decorators (must exist in registry.py)
from .registry import register_detector, register_classifier, register_segmenter  # type: ignore

# -----------------------------------------------------------------------------
# Backend imports (optional; guarded)
# -----------------------------------------------------------------------------
# Detection backends
SimulatedDetector = None
YoloDetector = None
_load_onnx_detector_impl: Callable[[Dict[str, Any]], Any] | None = None

try:
    from .simulate import SimulatedDetector  # provides SimulatedDetector()
except Exception as exc:  # pragma: no cover - optional backend
    log.debug("simulate backend not available: %s", exc)

try:
    from .yolo import YoloDetector  # YOLO (.pt) detector wrapper
except Exception as exc:  # pragma: no cover - optional backend
    log.debug("yolo backend not available: %s", exc)

try:
    # onnx_detector.py exposes a loader function `load_onnx_detector`
    # and classes (OnnxDetector, SimulatedOnnxDetector). We only need the loader.
    from .onnx_detector import load_onnx_detector as _load_onnx_detector_impl
except Exception as exc:  # pragma: no cover - optional backend
    log.debug("onnx_detector backend not available: %s", exc)

# Classification backends
TorchscriptClassifier = None
SimulatedClassifier = None
try:
    from .torchscript import TorchscriptClassifier, SimulatedClassifier
except Exception as exc:  # pragma: no cover - optional backend
    log.debug("torchscript backend not available: %s", exc)
try:
    # optional: onnx_classifier (if you also have an ONNX classifier wrapper)
    from .onnx_classifier import load_onnx_classifier  # type: ignore
except Exception:
    # not required for detector functionality
    pass

# Segmenter backends (optional)
try:
    from .onnx_segmenter import load_onnx_segmenter  # type: ignore
except Exception:
    pass

# -----------------------------------------------------------------------------
# Register detector loaders
# -----------------------------------------------------------------------------
# simulate detector
if SimulatedDetector is not None:
    @register_detector("simulate")
    def _load_sim_detector(cfg: Dict[str, Any]):
        """Return an instance of the simulated detector backend."""
        # Keep signature (cfg) to match registry.load_detector expectations.
        return SimulatedDetector()

# YOLO .pt detector
if YoloDetector is not None:
    @register_detector(".pt")
    def _load_yolo_pt(cfg: Dict[str, Any]):
        """
        Create a YoloDetector from cfg.
        Expected cfg keys: model_path, conf_threshold, iou_threshold, imgsz, device, half
        """
        return YoloDetector(
            cfg["model_path"],
            conf=float(cfg.get("conf_threshold", 0.25)),
            iou=float(cfg.get("iou_threshold", 0.45)),
            imgsz=int(cfg.get("imgsz", 640)),
            device=cfg.get("device"),   # "cuda"/"cpu"/None
            half=bool(cfg.get("half", False)),
        )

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
            "ONNX detector loader not installed or failed to import. "
            "Install core.models.onnx_detector requirements (onnxruntime, numpy, pillow) "
            "or check import errors in logs."
        )

# -----------------------------------------------------------------------------
# Register classifier loaders
# -----------------------------------------------------------------------------
# simulate classifier
if SimulatedClassifier is not None:
    @register_classifier("simulate")
    def _load_sim_classifier(cfg: Dict[str, Any]):
        n = int(cfg.get("n_classes") or cfg.get("num_classes") or 1000)
        return SimulatedClassifier(n_classes=n)

# Torchscript classifier (.pt / .ts)
if TorchscriptClassifier is not None:
    @register_classifier(".pt")
    @register_classifier(".ts")
    @register_classifier(".pth")
    def _load_ts_classifier(cfg: Dict[str, Any]):
        return TorchscriptClassifier(
            cfg["model_path"],
            device=str(cfg.get("device", "cpu")),
            imgsz=int(cfg.get("imgsz", 224)),
        )

# Optionally register ONNX classifier loader if present (kept minimal)
try:
    from .onnx_classifier import load_onnx_classifier  # type: ignore
    register_classifier(".onnx")(load_onnx_classifier)  # type: ignore
except Exception:
    # not required; skip silently (info-level)
    log.debug("onnx_classifier unavailable; skipping .onnx classifier registration")

# -----------------------------------------------------------------------------
# Register segmenter loaders (optional)
# -----------------------------------------------------------------------------
# If an onnx_segmenter loader was found above, register it under ".onnx"
try:
    from .onnx_segmenter import load_onnx_segmenter  # type: ignore
    register_segmenter(".onnx")(load_onnx_segmenter)  # type: ignore
except Exception:
    # no-op if segmenter not available
    pass

# -----------------------------------------------------------------------------
# End of registrations
# -----------------------------------------------------------------------------
log.debug("Model loader registry initialised.")
