# workers/eval_worker.py
from __future__ import annotations
from typing import Callable, Dict, Any, List, Tuple
from PyQt6.QtCore import QRunnable, pyqtSignal, QObject
import uuid, torch


class EvalSignals(QObject):
    """
    Qt signal hub for incremental and final evaluation results.
    """
    progress  = pyqtSignal(int)        # 0..100
    partial   = pyqtSignal(dict)       # {run_id, path, pred, pred_label, prob}
    resources = pyqtSignal(dict)       # {cpu, ram}
    done      = pyqtSignal(dict)       # final payload (see below)
    error     = pyqtSignal(str)
    log       = pyqtSignal(str)

    def __init__(self):
        super().__init__()


class EvalWorker(QRunnable):
    """
    Background evaluation job.

    Produces:
        {
          'run_id': str,
          'metric': str,                     # 'all' or the selected single metric
          'value': float,                    # primary value (f1_macro when 'all', else the single)
          'seen': int, 'total': int,
          'metrics': Dict[str, float],       # always present; when single → {'metric': value}
          'classes': Dict[str, int],         # class_name -> index
          'class_names': List[str],          # index-ordered names (for reports)
          'targets': List[int],              # all targets (for confusion matrix)
          'preds': List[int],                # all predictions
          'rows': List[Dict[str, Any]],      # per-sample rows for CSV (path, label, prob)
        }
    """

    def __init__(
        self,
        loader_fn: Callable[[], tuple],
        model_fn: Callable[[int], Any],
        metrics_fn: Callable[[int], Any],
        resource_sampler: Callable[[], Any],
        stop_flag: Callable[[], bool],
        model_name: str,
        metric_name: str,    # 'accuracy' / ... / 'all'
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

    def run(self) -> None:
        try:
            loader, num_classes = self.loader_fn()
            model  = self.model_fn(num_classes)
            metric = self.metrics_fn(num_classes)     # single OR multi
            total  = len(loader.dataset)
            done   = 0

            # Human-friendly labels
            idx_to_class = {v: k for k, v in loader.dataset.class_to_idx.items()}
            class_names: List[str] = [idx_to_class[i] for i in range(len(idx_to_class))]

            # Accumulators for reports
            all_targets: List[int] = []
            all_preds:   List[int] = []
            rows: List[Dict[str, Any]] = []

            for batch, targets, paths in loader:
                if self.stop_flag():
                    self.signals.log.emit("Stopped by user")
                    break

                preds, probs = model.predict(batch)  # preds: [B], probs: [B, C]
                metric.update(preds, targets)

                # collect for reports
                t_list = targets.tolist()
                p_list = preds.tolist()
                all_targets.extend(int(t) for t in t_list)
                all_preds.extend(int(p) for p in p_list)

                for i, pth in enumerate(paths):
                    pi   = int(p_list[i])
                    conf = float(probs[i].max().item())
                    rows.append({
                        "path": str(pth),
                        "pred_index": pi,
                        "pred_label": idx_to_class.get(pi, str(pi)),
                        "prob": conf,
                    })
                    self.signals.partial.emit({
                        'run_id': self.run_id,
                        'path': str(pth),
                        'pred': pi,
                        'pred_label': idx_to_class.get(pi, str(pi)),
                        'prob': conf,
                    })

                done += len(paths)
                self.signals.progress.emit(int(done * 100 / max(1, total)))

                rs = self.resource_sampler()
                self.signals.resources.emit({'cpu': rs.cpu_percent, 'ram': rs.ram_percent})

            # Compute metrics. Two shapes are supported:
            #   single: (value, {'metric_name': value})
            #   multi:  {'accuracy': ..., 'precision_macro': ..., ...}
            comp = metric.compute()

            if isinstance(comp, tuple):
                # single metric path
                primary_value, metrics_dict = comp
                metrics_out = dict(metrics_dict) if isinstance(metrics_dict, dict) else {
                    self.metric_name: float(primary_value)
                }
                primary_name = self.metric_name
            else:
                # multi-metric path
                metrics_out = dict(comp)
                primary_name = "f1_macro" if "f1_macro" in metrics_out else next(iter(metrics_out))
                primary_value = float(metrics_out[primary_name])

            payload = {
                'run_id': self.run_id,
                'metric': 'all' if not isinstance(comp, tuple) else self.metric_name,
                'value': float(primary_value),
                'seen': done,
                'total': total,
                'metrics': metrics_out,
                'classes': {k: v for k, v in loader.dataset.class_to_idx.items()},
                'class_names': class_names,
                'targets': all_targets,
                'preds': all_preds,
                'rows': rows,
            }
            self.signals.done.emit(payload)

        except Exception as e:
            self.signals.error.emit(str(e))
