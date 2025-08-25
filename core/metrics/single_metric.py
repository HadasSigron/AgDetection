# core/metrics/single_metric.py
from __future__ import annotations
from typing import Tuple, Dict
import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score,
)


class _SingleMetric:
    """
    Wrap exactly ONE classification metric.
    Expects `update(preds: LongTensor, targets: LongTensor)` with label indices,
    and `compute() -> (value: float, all_metrics: Dict[str,float])`.
    """

    def __init__(self, name: str, num_classes: int):
        self.name = name
        if name == "accuracy":
            self.m = MulticlassAccuracy(num_classes=num_classes)
        elif name == "precision_macro":
            self.m = MulticlassPrecision(num_classes=num_classes, average='macro')
        elif name == "recall_macro":
            self.m = MulticlassRecall(num_classes=num_classes, average='macro')
        elif name == "f1_macro":
            self.m = MulticlassF1Score(num_classes=num_classes, average='macro')
        else:
            raise ValueError(f"Unsupported metric: {name}")

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # preds are label indices already (argmax), as provided by EvalWorker
        self.m.update(preds, targets)

    def compute(self) -> Tuple[float, Dict[str, float]]:
        v = float(self.m.compute().item())
        return v, {self.name: v}


def build_single_metric(name: str, num_classes: int):
    return _SingleMetric(name, num_classes)
