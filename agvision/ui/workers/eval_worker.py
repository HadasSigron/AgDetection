"""QRunnable worker that calls core.runners.registry (placeholder)."""
from __future__ import annotations
from PyQt5.QtCore import QRunnable, pyqtSignal, QObject
from typing import Dict, Any
from core.runners.registry import get_runner
from core.datasets.coco_detection import COCODetectionAdapter

class EvalSignals(QObject):
    progress = pyqtSignal(int, int)  # (done, total) — אם תרצי לעדכן
    done = pyqtSignal(bool, dict)    # success, payload

class EvalWorker(QRunnable):
    def __init__(self, task_type: str, domain: str, benchmark_id: str, cfg: Dict[str, Any],
                 images_dir: str, annotations_json: str):
        super().__init__()
        self.sigs = EvalSignals()
        self.task_type = task_type
        self.domain = domain
        self.benchmark_id = benchmark_id
        self.cfg = dict(cfg)
        self.images_dir = images_dir
        self.annotations_json = annotations_json
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            ds = COCODetectionAdapter(self.images_dir, self.annotations_json)

            class CancelToken:
                def is_set(_self): return self._cancel

            self.cfg.setdefault("domain", self.domain)
            self.cfg.setdefault("benchmark_id", self.benchmark_id)

            runner = get_runner(self.task_type)  # → DetectorRunner עבור "Detection"
            metrics, artifacts = runner.run(ds, self.cfg, CancelToken())
            self.sigs.done.emit(True, {"metrics": metrics, "artifacts": artifacts})
        except Exception as e:
            self.sigs.done.emit(False, {"error": str(e)})
