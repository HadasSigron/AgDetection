# core/metrics/classification.py
from __future__ import annotations
from typing import Dict
import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score,
)

class ClsMetrics:
    """Wraps common classification metrics using TorchMetrics."""

    def __init__(self, num_classes: int):
        self.acc = MulticlassAccuracy(num_classes=num_classes)
        self.prec = MulticlassPrecision(num_classes=num_classes, average='macro')
        self.rec = MulticlassRecall(num_classes=num_classes, average='macro')
        self.f1 = MulticlassF1Score(num_classes=num_classes, average='macro')

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        self.acc.update(preds, targets)
        self.prec.update(preds, targets)
        self.rec.update(preds, targets)
        self.f1.update(preds, targets)

    def compute(self) -> Dict[str, float]:
        return {
            "accuracy": float(self.acc.compute().item()),
            "precision_macro": float(self.prec.compute().item()),
            "recall_macro": float(self.rec.compute().item()),
            "f1_macro": float(self.f1.compute().item()),
        }
