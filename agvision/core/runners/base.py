# core/runners/base.py
from typing import Dict, Any, Protocol, runtime_checkable
from core.types.runner_result import RunnerResult


@runtime_checkable
class BaseRunner(Protocol):
    """
    חוזה אחיד לכל ה-Runners (Classifier/Detector/Segmenter/…).
    כל מימוש חייב להחזיר RunnerResult עם:
      - metrics: Dict[str, float]
      - artifacts: Dict[str, str]
    """

    def run(self, dataset, config: Dict[str, Any], cancel_token) -> RunnerResult:
        """
        Execute evaluation of a model on the given dataset.

        Args:
            dataset: normalized dataset adapter (COCO/YOLO/VOC/masks) או Iterable פשוט בטסטים.
            config: dict של הגדרות ריצה (model path, batch size, device, metric preset, וכו').
            cancel_token: אובייקט עם is_set() שמאותת על ביטול ריצה.

        Returns:
            RunnerResult: {"metrics": {...}, "artifacts": {...}}
        """
        ...
