from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional, Dict, Any
from types import SimpleNamespace

# Canonical UI types as used across the app:
TaskType = Literal["Detection", "Classification", "Segmentation"]
DomainType = Literal["Weed", "Plant Disease", "Fruit", "Low-altitude Drone Imagery"]


# ---------------------------- normalization helpers ----------------------------

_TASK_ALIASES: Dict[str, TaskType] = {
    "detection": "Detection",
    "detector": "Detection",
    "detect": "Detection",
    "segmentation": "Segmentation",
    "segmenter": "Segmentation",
    "segment": "Segmentation",
    "classification": "Classification",
    "classifier": "Classification",
    "classify": "Classification",
    "Detection": "Detection",
    "Segmentation": "Segmentation",
    "Classification": "Classification",
}

_DOMAIN_ALIASES: Dict[str, DomainType] = {
    "p1": "Weed",
    "p2": "Plant Disease",
    "p3": "Fruit",
    "p4": "Low-altitude Drone Imagery",

    "weed": "Weed",
    "plant disease": "Plant Disease",
    "fruit": "Fruit",
    "low-altitude drone imagery": "Low-altitude Drone Imagery",
}


def _dict_to_ns(d: Dict[str, Any]) -> SimpleNamespace:
    """Recursively convert nested dicts to SimpleNamespace for dot-access (state.config.*)."""
    def rec(x):
        if isinstance(x, dict):
            return SimpleNamespace(**{k: rec(v) for k, v in x.items()})
        if isinstance(x, list):
            return [rec(v) for v in x]
        return x
    return rec(d)

def _normalize_task(value: Optional[str]) -> Optional[TaskType]:
    """Map arbitrary string (lower/upper/alias) into a valid TaskType or None."""
    if value is None:
        return None
    key = str(value).strip()
    return _TASK_ALIASES.get(key, _TASK_ALIASES.get(key.lower()))

def _normalize_domain(value: Optional[str]) -> Optional[DomainType]:
    if value is None:
        return None
    key = str(value).strip()
    return _DOMAIN_ALIASES.get(key, _DOMAIN_ALIASES.get(key.lower()))


# ------------------------------------ state ------------------------------------

@dataclass
class AppState:
    """
    Single source of truth for cross-screen and cross-component UI state.
    Screens and components receive this object and may mutate fields via setters.

    Notes:
    - 'config' holds app configuration loaded from YAML. Access via: state.config.nlp.*
    - TaskType/DomainType are normalized via setters to avoid mismatches.
    """

    # App-level configuration (populated at app startup from YAML)
    config: SimpleNamespace = field(default_factory=lambda: _dict_to_ns({
        "nlp": {
            "intent_embed_model": None,
            "intent_embed_clf_path": "",
            "intent_tfidf_clf_path": "",
            "intent_threshold": 0.55,
            "intent_margin": 0.07,
            "intent_mapping": {}
        }
    }))

    # High-level selection
    taskType: Optional[TaskType] = None
    domain: DomainType = "Weed"

    # Model info (populated by ModelUploader)
    model_file: Optional[str] = None
    model_size: Optional[int] = None
    model_mtime: Optional[float] = None

    # Auto-detection toggles/fields (autodetect later via core.registry.autodetect)
    model_auto: bool = True
    model_format: Optional[str] = None   # e.g., "onnx" | "torchscript" | "script"
    model_arch: Optional[str] = None
    labels_file: Optional[str] = None

    # Benchmark selection (populated by BenchmarkPicker or Intent routing)
    benchmark_id: Optional[str] = None
    benchmark_yaml: Optional[str] = None  # resolved YAML path (if/when available)
    benchmark_summary: Dict[str, Any] = field(default_factory=dict)

    # Run configuration (populated by RunControls)
    device: str = "Auto"   # "Auto" | "CPU" | "GPU"
    batch_size: int = 8
    metric_preset: str = "default"

    # Image processing selection (set by the Image Processing dialog)
    image_processing_algorithm: Optional[str] = None
    image_processing_params: Dict[str, Any] = field(default_factory=dict)

    # Lightweight preproc toggle (optional; kept for backward compatibility)
    preproc: Dict[str, Any] = field(default_factory=lambda: {
        "enabled": False,
        "algorithm": None,  # key
        "config": {},
    })

    # ------------------------------- setters API -------------------------------

    def set_task_type(self, task: Optional[str]) -> None:
        """Normalize any alias/lowercase into a canonical TaskType."""
        self.taskType = _normalize_task(task)

    def set_domain(self, tab: Optional[str]) -> None:
        """Normalize any alias/lowercase into a canonical DomainType."""
        normalized = _normalize_domain(tab)
        if normalized is not None:
            self.domain = normalized

    def set_benchmark(self, bench_id: Optional[str], yaml_path: Optional[str] = None,
                      summary: Optional[Dict[str, Any]] = None) -> None:
        """Set the currently selected benchmark (id + optional resolved YAML path + summary)."""
        self.benchmark_id = bench_id
        self.benchmark_yaml = yaml_path
        if summary is not None:
            self.benchmark_summary = dict(summary)

    # ------------------------------- intent routing ----------------------------

    def apply_intent_route(self, route: Dict[str, Any]) -> None:
        """
        Apply a mapping coming from 'nlp.intent_mapping'. Expected keys:
          - route["task"]      -> TaskType (normalized from str or None)
          - route["tab"]       -> DomainType (normalized from str or None)
          - route["benchmark"] -> benchmark id (str or None)
        """
        if "task" in route:
            self.set_task_type(route.get("task"))
        if "tab" in route:
            self.set_domain(route.get("tab"))
        if "benchmark" in route:
            self.set_benchmark(route.get("benchmark"))

    # --------------------------------- resets ----------------------------------

    def reset_model_selection(self) -> None:
        """Clear model-related fields (used when switching tasks/benchmarks)."""
        self.model_file = None
        self.model_size = None
        self.model_mtime = None
        self.model_format = None
        self.model_arch = None
        self.labels_file = None
        self.model_auto = True

    def reset_benchmark(self) -> None:
        """Clear benchmark selection (id/yaml/summary)."""
        self.benchmark_id = None
        self.benchmark_yaml = None
        self.benchmark_summary = {}

    def reset_run_config(self) -> None:
        """Restore run configuration to defaults."""
        self.device = "Auto"
        self.batch_size = 8
        self.metric_preset = "default"
