# workers/eval_worker.py
from __future__ import annotations
from typing import Callable, Dict, Any
from PyQt6.QtCore import QRunnable, pyqtSignal, QObject
import uuid, torch


class EvalSignals(QObject):
    progress = pyqtSignal(int)        # 0..100
    partial = pyqtSignal(dict)        # {run_id, path, pred, pred_label, prob}
    resources = pyqtSignal(dict)      # {cpu, ram}
    done = pyqtSignal(dict)           # {'run_id','metric','value','seen','total','metrics':{},'classes':{}}
    error = pyqtSignal(str)
    log = pyqtSignal(str)

    def __init__(self):
        super().__init__()


class EvalWorker(QRunnable):
    def __init__(
        self,
        loader_fn: Callable[[], tuple],
        model_fn: Callable[[int], Any],
        metrics_fn: Callable[[int], Any],
        resource_sampler: Callable[[], Any],
        stop_flag: Callable[[], bool],
        model_name: str,
        metric_name: str,
    ):
        super().__init__()
        self.signals = EvalSignals()
        self.loader_fn = loader_fn
        self.model_fn = model_fn
        self.metrics_fn = metrics_fn
        self.resource_sampler = resource_sampler
        self.stop_flag = stop_flag
        self.model_name = model_name
        self.metric_name = metric_name
        self.run_id = str(uuid.uuid4())

    def run(self):
        try:
            loader, num_classes = self.loader_fn()
            model = self.model_fn(num_classes)
            metric = self.metrics_fn(num_classes)   # single metric object
            total = len(loader.dataset)
            done = 0

            # index ↔ class name (for pretty partials)
            idx_to_class = {v: k for k, v in loader.dataset.class_to_idx.items()}

            for batch, targets, paths in loader:
                if self.stop_flag():
                    self.signals.log.emit("Stopped by user")
                    # נופלים לסיום – חישוב מדדים חלקיים עד כה
                    break

                preds, probs = model.predict(batch)
                # metric.update() תמיד עם logits/probs/labels? כאן אנחנו מזינים predictions (argmax) מול targets
                # single_metric שלנו תומך בקלט preds (labels) ו-targets
                metric.update(preds, targets)

                for i, pth in enumerate(paths):
                    pi = int(preds[i])
                    self.signals.partial.emit({
                        'run_id': self.run_id,
                        'path': pth,
                        'pred': pi,
                        'pred_label': idx_to_class.get(pi, str(pi)),
                        'prob': float(probs[i].max().item()),
                    })

                done += len(paths)
                self.signals.progress.emit(int(done * 100 / max(1, total)))

                rs = self.resource_sampler()
                self.signals.resources.emit({'cpu': rs.cpu_percent, 'ram': rs.ram_percent})

            # compute final/partial metrics
            value, full_metrics = metric.compute()   # returns (value, dict)
            self.signals.done.emit({
                'run_id': self.run_id,
                'metric': self.metric_name,
                'value': float(value),
                'seen': done,
                'total': total,
                'metrics': full_metrics,
                'classes': {k: v for k, v in loader.dataset.class_to_idx.items()},
            })

        except Exception as e:
            self.signals.error.emit(str(e))
