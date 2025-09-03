import os
import sys
import types
import pytest

@pytest.fixture(scope="session", autouse=True)
def qapp():
    """
    Create a single QApplication for the whole test session (offscreen).
    This speeds up tests that need Qt.
    """
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    return app


def _make_ultralytics_stub():
    m = types.ModuleType("ultralytics")
    class YOLO:
        def __init__(self, *args, **kwargs):
            self._path = args[0] if args else None
        def predict(self, *args, **kwargs):
            # tests will monkeypatch model instances when they need results
            return []
    m.YOLO = YOLO
    return m

def _make_torch_stub():
    m = types.ModuleType("torch")
    class Tensor: pass
    m.Tensor = Tensor
    # minimal helpers used in code; keep them simple
    m.as_tensor = lambda x, dtype=None: x
    m.empty = lambda *shape, **kw: []
    m.float32 = float
    m.long = int
    return m

def _make_torchmetrics_stub():
    # register the nested modules path used in imports:
    mean_ap_mod = types.ModuleType("torchmetrics.detection.mean_ap")
    class MeanAveragePrecision:
        def __init__(self, *a, **kw): pass
        def update(self, *a, **kw): pass
        def compute(self): return {}
    mean_ap_mod.MeanAveragePrecision = MeanAveragePrecision
    # place these entries so `from torchmetrics.detection.mean_ap import MeanAveragePrecision`
    sys.modules.setdefault("torchmetrics", types.ModuleType("torchmetrics"))
    sys.modules.setdefault("torchmetrics.detection", types.ModuleType("torchmetrics.detection"))
    sys.modules["torchmetrics.detection.mean_ap"] = mean_ap_mod
    return sys.modules["torchmetrics"]

def _make_cv2_stub():
    m = types.ModuleType("cv2")
    # default imread returns None (tests will monkeypatch to return arrays where needed)
    m.imread = lambda *a, **kw: None
    m.IMREAD_COLOR = 1
    return m

def _make_psutil_stub():
    m = types.ModuleType("psutil")
    class VM:
        def __init__(self, used): self.used = used
    m.cpu_percent = lambda interval=None: 0.0
    m.virtual_memory = lambda : VM(used=0)
    return m

# --- Put stubs into sys.modules. Use assignment to override installed packages.
# If you *want* to allow real packages if installed, use setdefault instead.
sys.modules["ultralytics"] = _make_ultralytics_stub()
sys.modules["torch"] = _make_torch_stub()
_sys_tm = _make_torchmetrics_stub()  # registers inner modules
sys.modules["cv2"] = _make_cv2_stub()
sys.modules["psutil"] = _make_psutil_stub()
# optional harmless stubs
sys.modules.setdefault("tensorflow", types.ModuleType("tensorflow"))

# 3) Provide a session-scoped QApplication fixture (single app instance)
@pytest.fixture(scope="session", autouse=True)
def qt_app():
    """Create a single QApplication for all tests that need it."""
    try:
        from PyQt6.QtWidgets import QApplication
    except Exception:
        # If PyQt6 not installed and tests don't require full GUI, skip creation.
        yield None
        return

    app = QApplication.instance() or QApplication([])
    yield app
    # don't call app.quit() — keep it until process exit

# 4) Optional convenience fixture to import the main module *after* mocks exist.
#    Tests can call import_main_module() to get a fresh import.
import importlib
def import_main_module():
    # ensure fresh import
    if "weed_bench.main" in sys.modules:
        del sys.modules["weed_bench.main"]
    return importlib.import_module("weed_bench.main")

@pytest.fixture
def import_main():
    return import_main_module

# 5) recommended: small timeout for hanging tests (requires pytest-timeout installed)
# You can put `timeout = 15` in pytest.ini instead if desired.
