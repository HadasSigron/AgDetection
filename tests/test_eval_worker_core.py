from __future__ import annotations
from typing import Any, Tuple
import torch
from torch.utils.data import DataLoader, Dataset
from core.metrics.classification import ClsMetrics
from workers.eval_worker import EvalWorker

class _TinyDS(Dataset):
    """A tiny dataset that returns normalized tensors ready for the model."""
    def __init__(self):
        self.class_to_idx = {"class_a": 0, "class_b": 1}
        self.samples = [("a.png", 0), ("b.png", 1), ("c.png", 1)]
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, y = self.samples[i]
        x = torch.zeros(3, 32, 32)  # already normalized dummy tensor
        return x, y, path

class _TinyModel:
    """Predict class 1 with high confidence for the last two items."""
    def __init__(self, num_classes: int): self.num_classes = num_classes
    def predict(self, batch: torch.Tensor):
        B = batch.shape[0]
        logits = torch.tensor([[2.0, 0.1]] * B, dtype=torch.float32)
        logits[-1, :] = torch.tensor([0.1, 2.0])
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        return preds, probs

class _ResLike:
    def __init__(self): self.cpu_percent, self.ram_percent = 1.0, 2.0

def _loader_fn() -> Tuple[DataLoader, int]:
    ds = _TinyDS()
    return DataLoader(ds, batch_size=2, shuffle=False, num_workers=0), 2

def _model_fn(num_classes: int) -> Any:
    return _TinyModel(num_classes)

def _metrics_fn(num_classes: int) -> Any:
    return ClsMetrics(num_classes)

def _resource_sampler():
    return _ResLike()

def _stop_flag() -> bool:
    return False

def test_eval_worker_emits_done_with_metrics(qtbot):
    # Arrange
    worker = EvalWorker(
        loader_fn=_loader_fn,
        model_fn=_model_fn,
        metrics_fn=_metrics_fn,
        resource_sampler=_resource_sampler,
        stop_flag=_stop_flag,
        model_name="dummy",
        metric_name="all",
    )
    results = {}
    worker.signals.done.connect(lambda d: results.setdefault("done", d))
    # Act
    worker.run()  # run synchronously for the test
    # Assert
    assert "done" in results
    d = results["done"]
    assert set(d["metrics"].keys()) >= {"accuracy", "precision_macro", "recall_macro", "f1_macro"}
    assert d["seen"] == 3 and d["total"] == 3
