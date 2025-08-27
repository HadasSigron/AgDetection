# workers/eval_worker.py
from __future__ import annotations
from typing import Callable, Dict, Any, List
from PyQt6.QtCore import QRunnable, pyqtSignal, QObject
import uuid

class EvalSignals(QObject):
    """
    Qt signal hub for incremental and final evaluation results.

    Signals:
        progress  (int)      : 0..100 progress percentage
        partial   (dict)     : {'run_id','path','pred','pred_label','prob'}
        resources (dict)     : {'cpu','ram'}
        done      (dict)     : final payload with metrics and aggregates
        error     (str)      : error message
        log       (str)      : textual log line
    """
    progress  = pyqtSignal(int)
    partial   = pyqtSignal(dict)
    resources = pyqtSignal(dict)
    done      = pyqtSignal(dict)
    error     = pyqtSignal(str)
    log       = pyqtSignal(str)

    def __init__(self):
        super().__init__()


class EvalWorker(QRunnable):
    """
    Background evaluation job.

    The metric object produced by `metrics_fn(num_classes)` may be either:
      * single-metric wrapper with `compute() -> (value: float, all_dict: Dict[str,float])`
      * multi-metrics wrapper (e.g., ClsMetrics) with `compute() -> Dict[str,float]`

    Emitted final payload shape:
        {
          'run_id': str,
          'metric': str,                     # 'all' or the selected single metric name
          'value': float,                    # primary value (f1_macro when 'all', else the single)
          'seen': int, 'total': int,
          'metrics': Dict[str, float],       # always present; when single → {'metric': value}
          'classes': Dict[str, int],         # class_name -> index
          'class_names': List[str],          # index-ordered names (for reports)
          'targets': List[int],              # all targets (for confusion matrix)
          'preds': List[int],                # all predictions
          'rows': List[Dict[str, Any]],      # per-sample rows for CSV (path, pred, prob, target)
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

            # Mapping: class index -> name, robust to non-contiguous indices
            idx_to_class = {v: k for k, v in loader.dataset.class_to_idx.items()}
            class_names: List[str] = [
                name for name, idx in sorted(loader.dataset.class_to_idx.items(), key=lambda kv: kv[1])
            ]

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

                # Accumulate for reports
                t_list = [int(t) for t in targets.tolist()]
                p_list = [int(p) for p in preds.tolist()]
                all_targets.extend(t_list)
                all_preds.extend(p_list)

                for i, pth in enumerate(paths):
                    pi   = p_list[i]
                    conf = float(probs[i].max().item())
                    rows.append({
                        "path": str(pth),
                        "pred_index": pi,
                        "pred_label": idx_to_class.get(pi, str(pi)),
                        "prob": conf,
                        "target": t_list[i],   # ← added target per row for CSV/reporting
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

            # Compute metrics:
            #   single: (value, {'metric_name': value})
            #   multi:  {'accuracy': ..., 'precision_macro': ..., ...}
            comp = metric.compute()

            if isinstance(comp, tuple):
                # single metric path
                primary_value, metrics_dict = comp
                metrics_out = dict(metrics_dict) if isinstance(metrics_dict, dict) else {
                    self.metric_name: float(primary_value)
                }
                metric_label_for_payload = self.metric_name
            else:
                # multi-metric path
                metrics_out = {k: float(v) for k, v in dict(comp).items()}
                metric_label_for_payload = 'all'

            # choose primary value deterministically
            if metric_label_for_payload == 'all':
                # prefer f1_macro if present, else first key
                primary_key = 'f1_macro' if 'f1_macro' in metrics_out else next(iter(metrics_out), 'accuracy')
                primary_value = float(metrics_out.get(primary_key, 0.0))
            else:
                primary_value = float(next(iter(metrics_out.values()))) if len(metrics_out) == 1 else float(
                    metrics_out.get(metric_label_for_payload, 0.0)
                )

            payload = {
                'run_id': self.run_id,
                'metric': metric_label_for_payload,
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
