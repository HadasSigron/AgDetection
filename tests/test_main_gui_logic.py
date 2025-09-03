import os
import sys
import types
import importlib
import pytest

# --- Helpers: create simple signal object like Qt signals used in Main ---
class SimpleSignal:
    def __init__(self):
        self._cbs = []
    def connect(self, cb):
        self._cbs.append(cb)
    def emit(self, *args, **kwargs):
        for cb in list(self._cbs):
            cb(*args, **kwargs)

class SimpleSignals:
    def __init__(self):
        self.progress = SimpleSignal()
        self.tick = SimpleSignal()
        self.done = SimpleSignal()
        self.error = SimpleSignal()

# --- Fixture: inject dummy heavy modules so importing weed_bench.main is safe ---
@pytest.fixture(autouse=True)
def dummy_heavy_modules(monkeypatch, tmp_path):
    """
    Before importing weed_bench.main we ensure the heavy modules it imports
    are present as safe mock modules so import doesn't try to load torch/ultralytics.
    """
    # create minimal fake weed_bench.evaluator_cls module
    mod_cls = types.ModuleType("weed_bench.evaluator_cls")
    class DummyClassEval:
        def __init__(self, **kwargs):
            # store args for inspection if needed
            self._init_kwargs = kwargs
        def run_batches(self, cancel_token):
            yield {"processed": 1, "total": 1, "run_dir": str(tmp_path)}
        def summarize(self):
            return {"acc": 0.5}
    mod_cls.ClassificationEvaluator = DummyClassEval

    # create minimal fake weed_bench.evaluator_det module
    mod_det = types.ModuleType("weed_bench.evaluator_det")
    class DummyDetEval:
        def __init__(self, **kwargs):
            self._init_kwargs = kwargs
        def run_batches(self, cancel_token):
            yield {"processed": 1, "total": 1, "run_dir": str(tmp_path)}
        def summarize(self):
            return {"mAP": 0.1}
    mod_det.DetectionEvaluator = DummyDetEval

    # create minimal fake weed_bench.worker module (EvalTask)
    mod_worker = types.ModuleType("weed_bench.worker")
    class DummyEvalTask:
        def __init__(self, evaluator, cancel_token):
            self.evaluator = evaluator
            self.cancel_token = cancel_token
            self.signals = SimpleSignals()
        def run(self):
            # simulate a short run: emit progress, tick, done
            self.signals.progress.emit(42)
            self.signals.tick.emit({"processed": 1, "total": 1, "run_dir": "."})
            self.signals.done.emit(self.evaluator.summarize())
        def cancel(self):
            self.cancel_token["stop"] = True
    mod_worker.EvalTask = DummyEvalTask

    # dummy psutil module
    mod_psutil = types.ModuleType("psutil")
    class VM:
        def __init__(self, used): self.used = used
    mod_psutil.cpu_percent = lambda interval=None: 11.7
    mod_psutil.virtual_memory = lambda : VM(used=2 * 1024**3)  # 2 GB used

    # inject into sys.modules
    monkeypatch.setitem(sys.modules, "weed_bench.evaluator_cls", mod_cls)
    monkeypatch.setitem(sys.modules, "weed_bench.evaluator_det", mod_det)
    monkeypatch.setitem(sys.modules, "weed_bench.worker", mod_worker)
    monkeypatch.setitem(sys.modules, "psutil", mod_psutil)

    # yield so this fixture is in effect during tests
    yield

    # (cleanup handled by monkeypatch fixture automatically)


# Utility to import module after ensuring env var (offscreen) set
def import_main_module():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    # drop from sys.modules if already loaded to ensure fresh import in test session
    if "weed_bench.main" in sys.modules:
        del sys.modules["weed_bench.main"]
    return importlib.import_module("weed_bench.main")

def test_on_run_missing_paths_shows_warning(monkeypatch):
    # Arrange
    M = import_main_module()
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = M.MainWin()

    called = {"warning": False}
    def fake_warning(*a, **k):
        called["warning"] = True
    monkeypatch.setattr(M.QMessageBox, "warning", fake_warning)

    # Act: no model/csv/images set
    w.on_run()

    # Assert: we saw a warning and run button wasn't disabled permanently
    assert called["warning"] is True
    assert w.btn_run.isEnabled()

def test_on_run_detection_requires_labels_dir(tmp_path, monkeypatch):
    # Arrange
    M = import_main_module()

    # prepare a CSV that looks like detection (has xmin/ymin/xmax/ymax)
    ds = tmp_path / "dd"
    ds.mkdir()
    csv = ds / "split.csv"
    csv.write_text("xmin,ymin,xmax,ymax\n1,2,3,4\n")
    model = tmp_path / "m.pt"; model.write_bytes(b"x")
    images_dir = str(ds)  # images_dir doesn't actually need content for this test

    monkeypatch.setattr(M.QFileDialog, "getOpenFileName", lambda *a, **k: (str(model), ""))
    monkeypatch.setattr(M.QFileDialog, "getExistingDirectory", lambda *a, **k: str(ds))

    # Make labels missing: create MainWin and set fields as if user chose files
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = M.MainWin()
    w.model_path = str(model)
    w.csv_path = str(csv)
    w.images_dir = images_dir
    w.labels_dir = ""  # missing

    flagged = {"warn": False}
    def fake_warn(*a, **k):
        flagged["warn"] = True
    monkeypatch.setattr(M.QMessageBox, "warning", fake_warn)

    # Act
    w.on_run()

    # Assert: we got a warning about missing labels and run button restored
    assert flagged["warn"] is True
    assert w.btn_run.isEnabled()

def test_background_task_flow_and_on_done_populates_table(monkeypatch, tmp_path):
    # Arrange: use dummy modules fixture so EvalTask will be our DummyEvalTask
    M = import_main_module()

    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])

    # create files and dataset layout so on_run's initial checks pass
    r = tmp_path / "r2"
    (r / "images").mkdir(parents=True)
    (r / "labels").mkdir(parents=True)
    csv = r / "split.csv"; csv.write_text("image,label\nx.jpg,cat\n")
    model = tmp_path / "m.pt"; model.write_bytes(b"x")

    # make sure QFileDialog would return those (not strictly needed here)
    monkeypatch.setattr(M.QFileDialog, "getOpenFileName", lambda *a, **k: (str(model), ""))
    monkeypatch.setattr(M.QFileDialog, "getExistingDirectory", lambda *a, **k: str(r))

    w = M.MainWin()
    w.model_path = str(model)
    w.csv_path = str(csv)
    w.images_dir = str(r / "images")
    w.labels_dir = str(r / "labels")

    # Prevent actual QThreadPool asynchronous start; call task.run synchronously
    w.pool.start = lambda task: task.run()

    # Prevent message boxes popping
    monkeypatch.setattr(M.QMessageBox, "critical", lambda *a, **k: None)
    monkeypatch.setattr(M.QMessageBox, "warning", lambda *a, **k: None)

    # Act: call on_run which will create EvalTask, wire signals and call pool.start (we replaced it)
    w.on_run()

    # After run completes, on_done should have populated the table and status
    assert w.table.rowCount() >= 1
    assert w.lab_status.text() == "Done"
    assert "acc" in w.lab_res.text() or "mAP" in w.lab_res.text()

def test_update_sys_uses_psutil(monkeypatch):
    # Arrange
    M = import_main_module()
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = M.MainWin()

    # Provide deterministic psutil values by patching psutil (fixture already did)
    # Act
    w.update_sys()

    # Assert: label updated with "CPU:" and percent formatting
    assert "CPU:" in w.lab_sys.text()
    assert "%" in w.lab_sys.text()
