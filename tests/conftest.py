# tests/conftest.py
import os
import sys
import types
from pathlib import Path
import pytest

# Prevent Qt from trying to open windows in tests early
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

def _make_dummy_module(name, attrs=None):
    m = types.ModuleType(name)
    if attrs:
        for k, v in attrs.items():
            setattr(m, k, v)
    return m

def _make_ultralytics_dummy():
    mod = types.ModuleType("ultralytics")
    class YOLO:
        def __init__(self, *a, **kw):
            pass
        def predict(self, *a, **kw):
            # default: empty list; tests will monkeypatch model where needed
            return []
    setattr(mod, "YOLO", YOLO)
    return mod

def _make_torchmetrics_dummy():
    """Create minimal torchmetrics and submodules with MeanAveragePrecision stub."""
    pkg = types.ModuleType("torchmetrics")
    det = types.ModuleType("torchmetrics.detection")
    mean_ap_mod = types.ModuleType("torchmetrics.detection.mean_ap")
    class MeanAveragePrecision:
        def __init__(self, *a, **kw): pass
        def update(self, *a, **kw): return None
        def compute(self): return {"map": 0.0}
    setattr(mean_ap_mod, "MeanAveragePrecision", MeanAveragePrecision)
    # register submodules in sys.modules for imports like 'from torchmetrics.detection.mean_ap import MeanAveragePrecision'
    sys.modules.setdefault("torchmetrics", pkg)
    sys.modules.setdefault("torchmetrics.detection", det)
    sys.modules.setdefault("torchmetrics.detection.mean_ap", mean_ap_mod)
    setattr(pkg, "detection", det)
    setattr(det, "mean_ap", mean_ap_mod)
    return pkg

def _make_torch_dummy():
    """
    Create a tiny torch dummy module. Important: Tensor is a dedicated class
    so isinstance checks against torch.Tensor behave correctly (won't match floats/numpy).
    """
    mod = types.ModuleType("torch")
    # Create a unique Tensor class that does NOT match numpy types
    class TorchTensor:
        def __init__(self, data=None):
            self._data = data
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self._data
    setattr(mod, "Tensor", TorchTensor)
    # minimal attributes that might be imported
    setattr(mod, "tensor", lambda x: TorchTensor(x))
    return mod

def _make_cv2_dummy():
    # simple cv2 stub with imread returning None by default
    return _make_dummy_module("cv2", {"imread": lambda *a, **k: None, "IMREAD_COLOR": 1})

# --- Insert mocks EARLY into sys.modules so imports during collection use them ---
# Only set defaults if not already present (don't override real installs if intentionally used)
sys.modules.setdefault("cv2", _make_cv2_dummy())
sys.modules.setdefault("ultralytics", _make_ultralytics_dummy())
sys.modules.setdefault("torchmetrics", _make_torchmetrics_dummy())
# torch dummy only if torch not installed; ensures isinstance() checks behave
sys.modules.setdefault("torch", _make_torch_dummy())
# also ensure tensorflow presence as harmless stub
sys.modules.setdefault("tensorflow", _make_dummy_module("tensorflow"))

# --- Fixtures (autouse) for extra protections and convenient monkeypatch access ---
@pytest.fixture(autouse=True)
def ensure_mocks_and_offscreen(monkeypatch):
    """
    Autouse fixture to ensure environment is set and to allow tests to override functions
    using monkeypatch.setattr('cv2.imread', ...) etc.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # ensure sys.modules entries exist (they were set at import-time above)
    # but allow monkeypatch to override specific attributes safely.
    # We don't replace sys.modules here to avoid disturbing early-import behavior.
    yield

@pytest.fixture(scope="session")
def project_root():
    """
    Find project root by searching upward for a directory that contains 'weed_bench'.
    Falls back to cwd.
    """
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "weed_bench").is_dir():
            return parent
    return Path.cwd()
