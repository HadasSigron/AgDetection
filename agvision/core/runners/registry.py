"""Runner registry mapping task to runner classes (placeholder)."""
from typing import Dict, Type
from .base import Runner
from .classifier_runner import ClassifierRunner
from .detector_runner import DetectorRunner
from .segmenter_runner import SegmenterRunner

REGISTRY: Dict[str, Type[Runner]] = {
    "Classification": ClassifierRunner,
    "Detection": DetectorRunner,
    "Segmentation": SegmenterRunner,
}

def get_runner(task: str) -> Runner:
    key = (task or "").strip().lower()
    if key not in REGISTRY:
        raise KeyError(f"Unknown task: {task}")
    return REGISTRY[key]()
