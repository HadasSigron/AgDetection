from __future__ import annotations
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
