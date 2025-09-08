# base_runner.py
from typing import Dict, Any, Protocol

class BaseRunner(Protocol):
    def run(self, dataset, config: Dict[str, Any], cancel_token) -> Dict[str, Dict]:
        """
        Execute evaluation of a model on the given dataset.

        Args:
            dataset: normalized dataset adapter (e.g., COCO, YOLO, VOC, masks) או Iterable פשוט בטסטים.
            config: configuration dictionary (model path, batch size, device, etc.).
            cancel_token: flag/event לעצירה.

        Returns:
            {
              "metrics": Dict[str, float],
              "artifacts": Dict[str, str]
            }
        """
        ...
