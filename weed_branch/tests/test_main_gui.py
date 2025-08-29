# tests/test_main_gui.py
import pytest
pytest.importorskip("pytestqt", reason="pytest-qt not installed")

from PyQt6.QtCore import QObject, pyqtSignal
from pytestqt.qtbot import QtBot


def test_main_window_basic(qtbot: QtBot, monkeypatch):
    """MainWindow should update status and table when EvalWorker finishes (no brittle header checks)."""
    import main as app_main
    import worker as worker_mod

    class DummyWorker(QObject):
        status = pyqtSignal(str)
        progress = pyqtSignal(int)
        partial = pyqtSignal(dict)
        finished = pyqtSignal(dict)

        def __init__(self, **kwargs):
            super().__init__()

        def start(self):
            # Simulate a very short run and completion
            self.status.emit("Loaded pairs…")
            self.partial.emit({"index": 1, "total": 1, "image": "x.png", "iou": 0.5})
            self.progress.emit(100)
            self.finished.emit({
                "run_id": "dummy",
                "num_pairs": 1,              # may be shown as “num_pairs (this pass)” in the table
                "miou": 0.5,                 # table may show “mIoU overall”
                "elapsed_sec": 0.01,
                "metrics": {"mean_iou_overall": 0.5},
                "artifacts": {"run_dir": "runs/dummy"}
            })

    # Replace real worker with Dummy that finishes immediately
    monkeypatch.setattr(worker_mod, "EvalWorker", DummyWorker, raising=True)

    w = app_main.MainWindow()
    qtbot.addWidget(w)
    w.onnx_path, w.images_dir, w.masks_dir = "x.onnx", "imgs", "masks"

    # Act
    w.run_eval()

    # Wait until table got at least one row filled via signals
    qtbot.waitUntil(lambda: w.tbl.rowCount() >= 1, timeout=2000)

    # Assert: finished state and some rows exist
    assert "Finished" in w.lbl_status.text()
    assert w.tbl.rowCount() >= 1

    # Looser checks: make sure key summary values appear somewhere in the first column
    headers = [w.tbl.item(r, 0).text() for r in range(w.tbl.rowCount())]
    # We don't require exact strings; just ensure some expected keywords appear.
    has_run_id = any("run_id" in h for h in headers)
    has_pairs  = any("num_pairs" in h for h in headers)  # covers “num_pairs (this pass)”
    has_miou   = any("iou" in h.lower() for h in headers)  # covers “miou” / “mIoU overall”
    has_time   = any("elapsed" in h.lower() for h in headers)

    assert has_run_id and has_pairs and has_miou and has_time
