# agvision/core/runners/registry.py
from __future__ import annotations

from typing import Dict, Type, overload, Any
from core.runners.base import BaseRunner
from core.config.schema import TaskType  # Enum
from .classifier_runner import ClassifierRunner
from .detector_runner import DetectorRunner
from .segmenter_runner import SegmenterRunner

# Map enums → runner classes
_REGISTRY: Dict[TaskType, Type[BaseRunner]] = {
    TaskType.classification: ClassifierRunner,
    TaskType.detection:     DetectorRunner,
    TaskType.segmentation:  SegmenterRunner,
}

@overload
def get_runner(task: TaskType) -> BaseRunner: ...
@overload
def get_runner(task: str) -> BaseRunner: ...

def get_runner(task: TaskType | str) -> BaseRunner:
    """
    Return a runner instance by task key.

    Accepts either a TaskType enum or a user string ("classification"/…).
    Raises KeyError on unknown tasks.
    """
    if isinstance(task, str):
        # Normalize user strings → Enum
        key = task.strip().lower()
        try:
            task_enum = TaskType(key)
        except Exception as e:
            raise KeyError(f"Unknown task: {task!r}") from e
    else:
        task_enum = task

    try:
        cls = _REGISTRY[task_enum]
    except KeyError as e:
        raise KeyError(f"No runner registered for task={task_enum.value!r}") from e
    return cls()  # type: ignore[return-value]
