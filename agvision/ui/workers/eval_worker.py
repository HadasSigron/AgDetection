# ui/workers/eval_worker.py
from __future__ import annotations
import time
from typing import Dict, Any
from PyQt6.QtCore import pyqtSignal, QThread, QObject
from core.background.cancel_token import CancelToken


class WorkerSignals(QObject):
    """
    Signals container that carries the result dict.
    Kept separate to avoid name collision with QThread.finished (void).
    """
    progress = pyqtSignal(int)
    log = pyqtSignal(str)
    # Use the historical PyQt object type to avoid signature issues in PyQt6:
    finished = pyqtSignal('PyQt_PyObject')  # will carry a plain Python dict

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)


class EvalWorker(QThread):
    """
    Background worker (MVP: simulation; later: real runners).

    NOTE:
    - Do NOT declare a 'finished' signal here (QThread already has a parameterless 'finished').
    - Tests listen to `worker.signals.finished`, so we emit through WorkerSignals.finished with a dict.
    """
    # Optional convenience signals for UI (no collision with QThread.finished)
    progress_update = pyqtSignal(int)
    log_update = pyqtSignal(str)

    def __init__(self, dataset: Dict[str, Any], config: Dict[str, Any], cancel: CancelToken):
        super().__init__()
        self.dataset = dataset
        self.config = config
        self.cancel = cancel

        # One signals instance, parented to this thread object to prevent GC.
        # Do NOT moveToThread; let Qt manage queued connections.
        self.signals = WorkerSignals(parent=self)

        # Bridge (optional): if UI also listens to these
        self.signals.progress.connect(self.progress_update)
        self.signals.log.connect(self.log_update)

    def run(self) -> None:
        steps = 50
        self.signals.log.emit(
            f"Starting run: task={self.config.get('taskType')} benchmark={self.dataset.get('benchmark_id')}"
        )
        start = time.time()

        for i in range(steps + 1):
            if self.cancel.is_set():
                break
            time.sleep(0.05)  # pytest monkeypatches this to no-op
            if i % 5 == 0:
                self.signals.log.emit(f"Processed {i}/{steps}…")
            self.signals.progress.emit(int(i / steps * 100))

        dur = time.time() - start

        # Plain Python dict that matches the test's expectation
        result: Dict[str, Any] = {
            "metrics": {
                "duration": float(round(dur, 3)),  # test expects "duration"
                "mAP@0.5": 0.42,
                "mAP@0.5:0.95": 0.25,
                "Precision": 0.65,
                "Recall": 0.58,
                "mIoU": 0.37,
                "Dice/F1": 0.54,
                "Accuracy": 0.81,
                "F1 (macro)": 0.78,
                "Latency (ms/img)": 12.7,
                "Params (M)": 7.1,
            },
            "artifacts": {"predictions_path": None},
        }

        # Emit exactly one positional argument (the dict) over a PyQt_PyObject signal
        self.signals.finished.emit(result)
