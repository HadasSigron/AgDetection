from typing import List, Dict, Any
import torch

class _FakeDataset:
    def __init__(self):
        self.class_to_idx = {"a":0, "b":1}
        self._len = 4
    def __len__(self): return self._len

class _FakeLoader:
    """Yields two mini batches; carries .dataset like a real DataLoader."""
    def __init__(self):
        self.dataset = _FakeDataset()
        self._calls = 0
    def __iter__(self):
        x1 = torch.randn(2,3,16,16); y1 = torch.tensor([0,1]); p1 = ["p1","p2"]
        x2 = torch.randn(2,3,16,16); y2 = torch.tensor([1,0]); p2 = ["p3","p4"]
        yield x1, y1, p1
        yield x2, y2, p2

class _FakeModel:
    def predict(self, batch):
        # make deterministic “probabilities”: argmax alternates 0/1
        b = batch.shape[0]
        probs = torch.zeros(b, 2, dtype=torch.float32)
        for i in range(b):
            probs[i, i % 2] = 1.0
        preds = probs.argmax(dim=1)
        return preds, probs

class _SingleMetricAgg:
    """compute()->(value,dict) shape."""
    def __init__(self, num_classes:int): self.correct = 0; self.total = 0
    def update(self, preds, targets):
        self.correct += (preds == targets).sum().item()
        self.total += preds.numel()
    def compute(self):
        acc = float(self.correct / max(1,self.total))
        return acc, {"accuracy": acc}

class _MultiMetricAgg:
    """compute()->dict shape."""
    def __init__(self, num_classes:int): self.correct = 0; self.total = 0
    def update(self, preds, targets):
        self.correct += (preds == targets).sum().item()
        self.total += preds.numel()
    def compute(self):
        acc = float(self.correct / max(1,self.total))
        return {"accuracy": acc, "f1_macro": acc}

class _Res:
    cpu_percent=12.0; ram_percent=34.0

def _resource_sampler():
    return _Res()

def _loader_fn():
    return _FakeLoader(), 2

def _stop_false():
    return False

def test_eval_worker_single_metric():
    from workers.eval_worker import EvalWorker
    w = EvalWorker(
        loader_fn=_loader_fn,
        model_fn=lambda n: _FakeModel(),
        metrics_fn=lambda n: _SingleMetricAgg(n),
        resource_sampler=_resource_sampler,
        stop_flag=_stop_false,
        model_name="mock",
        metric_name="accuracy",
    )
    # run synchronously
    captured = {}
    w.signals.done.connect(lambda m: captured.setdefault("m", m))
    w.run()
    m = captured["m"]
    assert m["metric"] == "accuracy"
    assert "metrics" in m and "accuracy" in m["metrics"]
    assert len(m["rows"]) == 4
    assert len(m["targets"]) == len(m["preds"]) == 4

def test_eval_worker_multi_metric():
    from workers.eval_worker import EvalWorker
    w = EvalWorker(
        loader_fn=_loader_fn,
        model_fn=lambda n: _FakeModel(),
        metrics_fn=lambda n: _MultiMetricAgg(n),
        resource_sampler=_resource_sampler,
        stop_flag=_stop_false,
        model_name="mock",
        metric_name="all",
    )
    captured = {}
    w.signals.done.connect(lambda m: captured.setdefault("m", m))
    w.run()
    m = captured["m"]
    assert m["metric"] == "all"
    assert "f1_macro" in m["metrics"]  # primary selection prefers f1_macro if present
