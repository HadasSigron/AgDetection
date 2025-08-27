import torch
import types

class _DummyNet(torch.nn.Module):
    """Tiny mock model: global average pool + linear head."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, kernel_size=1)
        self.head = torch.nn.Linear(4, num_classes)

    def forward(self, x):
        x = self.conv(x)                    # [B,4,H,W]
        x = x.mean(dim=(2,3))               # [B,4]
        return self.head(x)                 # [B,K]

def _patch_timm(monkeypatch):
    # Replace timm.create_model with our dummy
    import timm
    def fake_create(model_name, pretrained=True, num_classes=2):
        return _DummyNet(num_classes)
    monkeypatch.setattr(timm, "create_model", fake_create, raising=True)

def _rand_batch(b=2, h=64, w=64):
    return torch.randn(b, 3, h, w)

def test_timm_classifier_off(monkeypatch):
    _patch_timm(monkeypatch)
    from core.models.timm_classifier import TimmClassifier
    clf = TimmClassifier("resnet18", num_classes=3, use_tta=False, tta_level="off")
    preds, probs = clf.predict(_rand_batch())
    assert preds.shape[0] == probs.shape[0]
    assert probs.shape[1] == 3

def test_timm_classifier_standard_tta(monkeypatch):
    _patch_timm(monkeypatch)
    from core.models.timm_classifier import TimmClassifier
    clf = TimmClassifier("resnet18", num_classes=3, use_tta=True, tta_level="standard")
    preds, probs = clf.predict(_rand_batch())
    assert preds.shape[0] == probs.shape[0] == 2
    assert probs.shape[1] == 3

def test_timm_classifier_heavy_tta(monkeypatch):
    _patch_timm(monkeypatch)
    from core.models.timm_classifier import TimmClassifier
    clf = TimmClassifier("resnet18", num_classes=4, use_tta=True, tta_level="heavy")
    preds, probs = clf.predict(_rand_batch())
    assert probs.shape == (2, 4)
