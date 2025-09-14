from typing import Dict, Any, Protocol, runtime_checkable
from agvision.core.types.runner_result import RunnerResult


@runtime_checkable
class BaseRunner(Protocol):
    """
    Unified contract for all Runners (Classifier/Detector/Segmenter/…).
    Every implementation must return a RunnerResult with:
      - metrics: Dict[str, float]
      - artifacts: Dict[str, str]
    """

    def run(self, dataset, config: Dict[str, Any], cancel_token) -> RunnerResult:
        """
        Execute evaluation of a model on the given dataset.

        Args:
            dataset: normalized dataset adapter (COCO/YOLO/VOC/masks) 
                     or a simple Iterable in tests.
            config: dictionary of run settings (model path, batch size, device,
                    metric preset, etc.).
            cancel_token: object with is_set() that signals run cancellation.

        Returns:
            RunnerResult: {"metrics": {...}, "artifacts": {...}}
        """
        ...
Runner = BaseRunner