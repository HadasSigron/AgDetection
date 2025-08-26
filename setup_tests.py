#!/usr/bin/env python3
"""
Create a complete pytest scaffold (tests/ + pytest.ini) for the project.

- Generates:
    pytest.ini
    tests/conftest.py
    tests/test_dataset_adapter.py
    tests/test_hashing.py
    tests/test_metrics_single_and_multi.py
    tests/test_timm_classifier_tta.py
    tests/test_reporter.py
    tests/test_store_sqlite.py
    tests/test_resource_monitor.py
    tests/test_eval_worker_core.py

- Safe by default: will not overwrite existing files unless --force is passed.
Usage:
    python setup_tests.py
    python setup_tests.py --force
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
TESTS = ROOT / "tests"

FILES: dict[str, str] = {
    "pytest.ini": """[pytest]
testpaths = tests
addopts = -ra -q --maxfail=1 --disable-warnings --cov=core --cov=workers --cov-report=term-missing
filterwarnings =
    ignore::DeprecationWarning
""",
    "tests/conftest.py": '''from __future__ import annotations
from pathlib import Path
import pytest
from PIL import Image
import torch

@pytest.fixture
def tmp_dataset(tmp_path: Path) -> Path:
    """
    Create a tiny labeled folder dataset:
        root/
          class_a/img_0.png, img_1.png
          class_b/img_2.png
    """
    root = tmp_path / "data"
    (root / "class_a").mkdir(parents=True)
    (root / "class_b").mkdir(parents=True)

    def _mkimg(path: Path, color=(128, 200, 80)):
        img = Image.new("RGB", (64, 64), color)
        img.save(path)

    _mkimg(root / "class_a" / "img_0.png", (255, 0, 0))
    _mkimg(root / "class_a" / "img_1.png", (0, 255, 0))
    _mkimg(root / "class_b" / "img_2.png", (0, 0, 255))
    return root

@pytest.fixture
def cpu_device() -> str:
    """Force CPU in tests to avoid GPU dependencies."""
    return "cpu"

@pytest.fixture
def logits_pair() -> tuple[torch.Tensor, torch.Tensor]:
    """
    Two deterministic logits tensors for testing TTA averaging:
      - batch of 2 samples, 3 classes.
    """
    a = torch.tensor([[2.0, 1.0, 0.0],
                      [0.1, 0.2, 3.0]], dtype=torch.float32)
    b = torch.tensor([[1.0, 2.0, 0.0],
                      [0.2, 0.1, 3.0]], dtype=torch.float32)
    return a, b
''',
    "tests/test_dataset_adapter.py": '''from __future__ import annotations
import pytest
from pathlib import Path
from core.datasets.plantdoc_adapter import PlantDocDataset

def test_dataset_loads_images_and_classes(tmp_dataset: Path):
    # Arrange
    root = tmp_dataset
    # Act
    ds = PlantDocDataset(root, transform=PlantDocDataset.default_transforms(224))
    # Assert
    assert len(ds) == 3, "Should enumerate 3 images"
    assert set(ds.class_to_idx.keys()) == {"class_a", "class_b"}
    x, y, p = ds[0]
    assert x.shape[0] == 3 and x.ndim == 3
    assert isinstance(y, int)
    assert p.endswith(".png")

def test_make_loader_returns_dataloader(tmp_dataset: Path):
    # Arrange
    root = tmp_dataset
    # Act
    loader = PlantDocDataset.make_loader(root, batch_size=2, num_workers=0, size=224)
    # Assert
    batch = next(iter(loader))
    imgs, labels, paths = batch
    assert imgs.shape[0] <= 2
    assert len(labels) == imgs.shape[0]
    assert len(paths) == imgs.shape[0]

def test_dataset_errors_on_empty_root(tmp_path: Path):
    # Arrange
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    # Act / Assert
    with pytest.raises(ValueError):
        PlantDocDataset(empty_root)
''',
    "tests/test_hashing.py": '''from __future__ import annotations
from pathlib import Path
from core.utils.hashing import sample_key_for

def test_sample_key_for_returns_stable_fields(tmp_path: Path):
    # Arrange
    f = tmp_path / "x.png"
    f.write_bytes(b"abc")
    # Act
    d = sample_key_for(f)
    # Assert
    assert set(d.keys()) >= {"path", "mtime", "size"}
    assert d["path"].endswith("x.png")
    assert d["size"] == 3
''',
    "tests/test_metrics_single_and_multi.py": '''from __future__ import annotations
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
''',
    "tests/test_timm_classifier_tta.py": '''from __future__ import annotations
from typing import Callable
import torch
import pytest
from core.models.timm_classifier import TimmClassifier

class _FakeNet(torch.nn.Module):
    """Minimal fake head: returns given logits generator per forward call."""
    def __init__(self, logits_fn: Callable[[], torch.Tensor]):
        super().__init__()
        self._fn = logits_fn
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._fn()

def _fake_create_model(model_name: str, pretrained: bool, num_classes: int):
    raise RuntimeError("You must monkeypatch timm.create_model in each test.")

@pytest.fixture(autouse=True)
def patch_timm(monkeypatch):
    # Provide a namespace with create_model that we override in tests as needed.
    import types
    fake_timm = types.SimpleNamespace(create_model=_fake_create_model)
    monkeypatch.setitem(dict(globals()), "timm", fake_timm)
    yield

def test_predict_without_tta_uses_single_forward(monkeypatch, cpu_device):
    # Arrange: logits are constant for the whole batch
    logits = torch.tensor([[2.0, 1.0], [0.1, 3.0]], dtype=torch.float32)
    call_count = {"n": 0}
    def logits_fn():
        call_count["n"] += 1
        return logits
    def create_model(*args, **kwargs):
        return _FakeNet(logits_fn)
    monkeypatch.setattr("core.models.timm_classifier.timm.create_model", create_model)
    model = TimmClassifier("resnet18", num_classes=2, device=cpu_device, use_tta=False)
    batch = torch.randn(2, 3, 64, 64)
    # Act
    preds, probs = model.predict(batch)
    # Assert
    assert call_count["n"] == 1, "Should call the net exactly once when TTA is off"
    assert preds.shape == (2,)
    assert probs.shape == (2, 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)

def test_predict_with_tta_averages_probabilities(monkeypatch, cpu_device, logits_pair):
    # Arrange
    a, b = logits_pair
    calls = {"i": 0}
    def logits_fn():
        calls["i"] += 1
        return a if calls["i"] % 2 == 1 else b
    def create_model(*args, **kwargs):
        return _FakeNet(logits_fn)
    monkeypatch.setattr("core.models.timm_classifier.timm.create_model", create_model)
    model = TimmClassifier("resnet18", num_classes=3, device=cpu_device, use_tta=True, tta_level="lite")
    batch = torch.randn(2, 3, 64, 64)
    # Act
    preds, probs = model.predict(batch)
    # Assert
    assert calls["i"] == 2, "TTA(lite) should make two forward calls"
    assert probs.shape == (2, 3)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)
''',
    "tests/test_reporter.py": '''from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from core.reporting.reporter import Reporter

def test_reporter_saves_metrics_and_predictions(tmp_path: Path):
    # Arrange
    rep = Reporter(tmp_path)
    payload = {
        "run_id": "abc",
        "metrics": {"accuracy": 0.9, "f1_macro": 0.8},
        "class_names": ["class_a", "class_b"],
        "targets": [0, 1, 0, 1],
        "preds": [0, 1, 1, 1],
        "rows": [
            {"path": "/p/0.png", "pred_index": 0, "pred_label": "class_a", "prob": 0.7},
            {"path": "/p/1.png", "pred_index": 1, "pred_label": "class_b", "prob": 0.9},
        ],
    }
    # Act
    rep.save_metrics("abc", payload)
    rep.save_predictions("abc", payload["rows"])
    rep.save_confmat("abc", payload["targets"], payload["preds"], payload["class_names"])
    # Assert
    assert (tmp_path / "abc_metrics.json").exists()
    assert (tmp_path / "abc_preds.csv").exists()
    assert (tmp_path / "abc_confusion.png").exists()
    with open(tmp_path / "abc_metrics.json", "r", encoding="utf-8") as fh:
        data = json.load(fh)
    assert "metrics" in data and "accuracy" in data["metrics"]
    df = pd.read_csv(tmp_path / "abc_preds.csv")
    assert {"path", "pred_index", "pred_label", "prob"} <= set(df.columns)
''',
    "tests/test_store_sqlite.py": '''from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from core.persistence.store import ResultStore

def test_store_upsert_and_summary(tmp_path: Path):
    # Arrange
    db = tmp_path / "results.sqlite"
    store = ResultStore(db)
    key = SimpleNamespace(path="X.png", mtime=123.0, size=3)
    # Act
    store.upsert_sample(run_id="run1", key=key, pred_class=1, prob=0.75)
    store.save_summary(run_id="run1",
                       meta={"dataset_root": "/root", "model_name": "resnet18"},
                       metrics={"accuracy": 0.5})
    # Assert
    assert db.exists() and db.stat().st_size > 0
''',
    "tests/test_resource_monitor.py": '''from __future__ import annotations
from core.utils.resource_monitor import ResourceMonitor

def test_resource_monitor_sample_returns_fields():
    # Arrange
    mon = ResourceMonitor()
    # Act
    s = mon.sample()
    # Assert
    assert hasattr(s, "cpu_percent")
    assert hasattr(s, "ram_percent")
    assert 0.0 <= s.cpu_percent <= 100.0
    assert 0.0 <= s.ram_percent <= 100.0
''',
    "tests/test_eval_worker_core.py": '''from __future__ import annotations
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
''',
}

def write_file(path: Path, content: str, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        print(f"SKIP  {path}  (exists; use --force to overwrite)")
        return
    path.write_text(content, encoding="utf-8")
    print(f"WRITE {path}")

def main() -> int:
    ap = argparse.ArgumentParser(description="Generate pytest scaffold.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing files.")
    args = ap.parse_args()

    for rel, content in FILES.items():
        write_file(ROOT / rel, content, force=args.force)

    print("\nDone. Run tests with:\n  pytest\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
