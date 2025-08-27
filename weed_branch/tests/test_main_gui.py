# tests/test_main_gui.py
import pytest
pytest.importorskip("pytestqt", reason="pytest-qt not installed")

from PyQt6.QtCore import QObject, pyqtSignal
from pytestqt.qtbot import QtBot


def test_main_window_basic(qtbot: QtBot, monkeypatch):
    import main as app_main
    import worker as worker_mod

    class DummyWorker(QObject):
        status = pyqtSignal(str)
        progress = pyqtSignal(int)
        partial = pyqtSignal(dict)
        finished = pyqtSignal(dict)

        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs

        def start(self):
            # מדמה ריצה וסיום מיידי
            self.status.emit("Loaded pairs…")
            self.partial.emit({"index": 1, "total": 1, "image": "x.png", "iou": 0.5})
            self.progress.emit(100)
            self.finished.emit({
                "run_id": "dummy",
                "num_pairs": 1,
                "miou": 0.5,
                "elapsed_sec": 0.01,
                "artifacts": {"run_dir": "runs/dummy"}
            })

    # החלפת ה־Worker האמיתי ב־Dummy
    monkeypatch.setattr(worker_mod, "EvalWorker", DummyWorker, raising=True)

    w = app_main.MainWindow()
    qtbot.addWidget(w)
    w.onnx_path = "x.onnx"
    w.images_dir = "imgs"
    w.masks_dir = "masks"

    w.run_eval()  # מפעיל DummyWorker.start()

    # נותנים ללופ של Qt זמן לעבד את הסיגנלים ולמלא את הטבלה
    qtbot.waitUntil(lambda: w.tbl.rowCount() >= 1, timeout=2000)

    assert w.tbl.rowCount() >= 1
    assert "Finished" in w.lbl_status.text()
