from __future__ import annotations
import torch
from core.metrics.single_metric import build_single_metric
from core.metrics.classification import ClsMetrics

def test_single_metric_accuracy_sanity():
    # Arrange
    m = build_single_metric("accuracy", num_classes=3)
    preds = torch.tensor([0, 1, 2, 1])
    targets = torch.tensor([0, 1, 2, 0])
    # Act
    m.update(preds, targets)
    value, d = m.compute()
    # Assert
    assert 0.0 <= value <= 1.0
    assert "accuracy" in d and abs(value - d["accuracy"]) < 1e-6

def test_multi_metrics_return_all_scores():
    # Arrange
    m = ClsMetrics(num_classes=3)
    preds = torch.tensor([0, 1, 2, 1, 1, 2])
    targets = torch.tensor([0, 1, 2, 0, 2, 2])
    # Act
    m.update(preds, targets)
    out = m.compute()
    # Assert
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro"):
        assert k in out
        assert 0.0 <= out[k] <= 1.0
