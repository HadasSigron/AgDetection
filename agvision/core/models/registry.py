
# core/models/registry.py
"""
Model loader registry.

Responsibilities:
 - Provide decorator-based registration for detector / classifier / segmenter loaders.
 - Autoload built-in loader modules (best-effort; failures are logged).
 - Expose stable loader APIs: load_detector, load_classifier, load_segmenter.
 - Provide helper introspection functions for diagnostics.

Notes:
 - Keys are normalized to lowercase and commonly use file suffixes (e.g. ".onnx", ".pt")
   or logical names like "simulate".
 - This module avoids noisy output and uses logging instead.
"""

from __future__ import annotations

import logging
from pathlib import Path
from agvision.core.logging_config import get_logger
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)

# -------------------- registries --------------------
_DETECTOR_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
_CLASSIFIER_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
_SEGMENTER_LOADERS: Dict[str, Callable[[Dict[str, Any]], Any]] = {}

# Guard to ensure builtins are autoloaded only once per process import
_AUTOLOADED = False


# -------------------- utilities --------------------
def _normalize_key(kind: str) -> str:
    """
    Normalize a registration key:
      - lowercase
      - ensure file suffixes start with '.' (".onnx", ".pt")
      - keep logical names untouched (e.g. "simulate")
    """
    if kind is None:
        return ""
    s = str(kind).strip().lower()
    if not s:
        return s
    # If looks like a file extension without dot, add it (e.g., "onnx" -> ".onnx")
    if not s.startswith(".") and len(s) <= 10 and all(ch.isalnum() for ch in s):
        return f".{s}"
    return s


def _resolve_model_path_from_config(cfg: Dict[str, Any]) -> str:
    """
    Robustly extract a model path from common config keys.
    Accepts: model_path, weights, path
    """
    for k in ("model_path", "weights", "path", "file"):
        v = cfg.get(k)
        if v:
            return str(v)
    return ""


# -------------------- decorator factories --------------------
def register_detector(kind: str):
    """Decorator to register a detector loader for a given kind."""
    key = _normalize_key(kind)

    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _DETECTOR_LOADERS[key] = fn
        log.debug("Registered detector loader for key=%s -> %s", key, getattr(fn, "__name__", str(fn)))
        return fn

    return deco


def register_classifier(kind: str):
    """Decorator to register a classifier loader for a given kind."""
    key = _normalize_key(kind)

    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _CLASSIFIER_LOADERS[key] = fn
        log.debug("Registered classifier loader for key=%s -> %s", key, getattr(fn, "__name__", str(fn)))
        return fn

    return deco


def register_segmenter(kind: str):
    """Decorator to register a segmenter loader for a given kind."""
    key = _normalize_key(kind)

    def deco(fn: Callable[[Dict[str, Any]], Any]):
        _SEGMENTER_LOADERS[key] = fn
        log.debug("Registered segmenter loader for key=%s -> %s", key, getattr(fn, "__name__", str(fn)))
        return fn

    return deco


# -------------------- autoload built-in plugins --------------------
def _autoload_builtin_plugins() -> None:
    """
    Import built-in loader modules so their @register_* decorators run.
    Failures are logged (not raised) so the package remains importable without optional deps.
    This is idempotent and will run only once per process import.
    """
    global _AUTOLOADED
    if _AUTOLOADED:
        return

    _AUTOLOADED = True
    # Attempt safe imports; keep names minimal to avoid unused-import linting issues.
    modules = [
        ("simulate", "simulate"),
        ("onnx_classifier", "onnx_classifier"),
        ("onnx_segmenter", "onnx_segmenter"),
        ("onnx_detector", "onnx_detector"),
        ("yolo", "yolo"),
        ("torchscript", "torchscript"),
    ]
    for mod_name, mod_hint in modules:
        try:
            # Import relative module: core.models.<mod_name>
            __import__(f"{__name__}.{mod_name}", fromlist=["*"])
            log.debug("Autoloaded model backend: %s", mod_name)
        except Exception as exc:
            # Optional backends are expected to possibly fail (missing deps); log at debug.
            log.debug("Autoload skip: core.models.%s (reason: %s)", mod_name, exc)


# Autoload on import so registry decorators in plugins run by default.
_autoload_builtin_plugins()


# -------------------- introspection helpers --------------------
def list_detector_loaders() -> Dict[str, Callable[[Dict[str, Any]], Any]]:
    """Return a shallow copy of registered detector loaders (key -> loader)."""
    return dict(_DETECTOR_LOADERS)


def list_classifier_loaders() -> Dict[str, Callable[[Dict[str, Any]], Any]]:
    """Return a shallow copy of registered classifier loaders (key -> loader)."""
    return dict(_CLASSIFIER_LOADERS)


def list_segmenter_loaders() -> Dict[str, Callable[[Dict[str, Any]], Any]]:
    """Return a shallow copy of registered segmenter loaders (key -> loader)."""
    return dict(_SEGMENTER_LOADERS)


# -------------------- loader resolution --------------------
def _choose_loader_by_key(kind_key: str, registry: Dict[str, Callable]) -> Optional[Callable[[Dict[str, Any]], Any]]:
    """
    Choose a loader by exact key match. Returns loader or None.
    Key must be already normalized (use _normalize_key).
    """
    return registry.get(kind_key)


def _choose_loader_by_path_suffix(path: str, registry: Dict[str, Callable]) -> Optional[Callable[[Dict[str, Any]], Any]]:
    """
    Resolve loader by file suffix of the given path. Returns loader or None.
    """
    if not path:
        return None
    ext = Path(path).suffix.lower()
    if not ext:
        return None
    return registry.get(ext)


# -------------------- public load API --------------------
def load_detector(config: Dict[str, Any]) -> Any:
    """
    Load a detector using provided config.

    Supported config keys:
      - simulate: bool (if True and a "simulate" loader is registered, it will be used)
      - kind: explicit loader kind / key (e.g. ".onnx", "simulate")
      - model_path / weights / path: file path used to infer loader by extension

    Returns:
      The object returned by the chosen loader.

    Raises:
      RuntimeError if no suitable loader was found or required fields missing.
    """
    _autoload_builtin_plugins()

    # 1) explicit simulate override
    if bool(config.get("simulate", False)):
        sim = _DETECTOR_LOADERS.get(_normalize_key("simulate"))
        if sim:
            return sim(config)
        # If simulate requested but not registered, fall through to error.

    # 2) kind override
    kind_raw = config.get("kind")
    if kind_raw:
        loader = _choose_loader_by_key(_normalize_key(str(kind_raw)), _DETECTOR_LOADERS)
        if loader:
            return loader(config)
        raise RuntimeError(f"Requested detector kind {kind_raw!r} is not registered. Known: {list(_DETECTOR_LOADERS.keys())}")

    # 3) infer from model path
    mp = _resolve_model_path_from_config(config)
    if not mp:
        raise RuntimeError("model_path (or weights/path) is required for detector loading when simulate/kind are not provided.")
    loader = _choose_loader_by_path_suffix(mp, _DETECTOR_LOADERS)
    if loader:
        return loader(config)

    raise RuntimeError(
        f"Unsupported detector format for model_path={mp!r}. "
        f"Register a loader via register_detector() or provide config['kind']."
    )


def load_classifier(config: Dict[str, Any]) -> Any:
    """
    Load a classifier using provided config.

    Supported config keys are similar to load_detector.
    """
    _autoload_builtin_plugins()

    if bool(config.get("simulate", False)):
        sim = _CLASSIFIER_LOADERS.get(_normalize_key("simulate"))
        if sim:
            return sim(config)

    kind_raw = config.get("kind")
    if kind_raw:
        loader = _choose_loader_by_key(_normalize_key(str(kind_raw)), _CLASSIFIER_LOADERS)
        if loader:
            return loader(config)
        raise RuntimeError(f"Requested classifier kind {kind_raw!r} is not registered. Known: {list(_CLASSIFIER_LOADERS.keys())}")

    mp = _resolve_model_path_from_config(config)
    if not mp:
        raise RuntimeError("model_path (or weights/path) is required for classifier loading when simulate/kind are not provided.")
    loader = _choose_loader_by_path_suffix(mp, _CLASSIFIER_LOADERS)
    if loader:
        return loader(config)

    raise RuntimeError(
        f"Unsupported classifier format for model_path={mp!r}. "
        f"Register a loader via register_classifier() or provide config['kind']."
    )


def load_segmenter(config: Dict[str, Any]) -> Any:
    """
    Load a segmenter using provided config.

    Supported config keys are similar to load_detector.
    """
    _autoload_builtin_plugins()

    if bool(config.get("simulate", False)):
        sim = _SEGMENTER_LOADERS.get(_normalize_key("simulate"))
        if sim:
            return sim(config)

    kind_raw = config.get("kind")
    if kind_raw:
        loader = _choose_loader_by_key(_normalize_key(str(kind_raw)), _SEGMENTER_LOADERS)
        if loader:
            return loader(config)
        raise RuntimeError(f"Requested segmenter kind {kind_raw!r} is not registered. Known: {list(_SEGMENTER_LOADERS.keys())}")

    mp = _resolve_model_path_from_config(config)
    if not mp:
        raise RuntimeError("model_path (or weights/path) is required for segmenter loading when simulate/kind are not provided.")
    loader = _choose_loader_by_path_suffix(mp, _SEGMENTER_LOADERS)
    if loader:
        return loader(config)

    raise RuntimeError(
        f"Unsupported segmenter format for model_path={mp!r}. "
        f"Register a loader via register_segmenter() or provide config['kind']."
    )
