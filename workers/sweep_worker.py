# workers/sweep_worker.py
from __future__ import annotations
from typing import Callable, Dict, Any, List, Iterable
from PyQt6.QtCore import QRunnable, pyqtSignal, QObject
from contextlib import suppress
import uuid, csv
from pathlib import Path

class SweepSignals(QObject):
    """
    Qt signal hub for a *sweep* execution.
    - progress: overall percentage across all configurations (0..100).
    - item_done: emitted when a single configuration finishes with its summary dict.
    - done: emitted once with a sweep-wide payload (e.g., CSV path).
    - log / error: human-readable messages.
    """
    progress  = pyqtSignal(int)
    item_done = pyqtSignal(dict)
    done      = pyqtSignal(dict)
    log       = pyqtSignal(str)
    error     = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()


class SweepWorker(QRunnable):
    """
    Run a sweep of evaluation configurations sequentially in the background.

    Each configuration item is a dict with keys:
        {
          "model_name": str,
          "input_size": int,
          "tta_level":  str,       # 'off' | 'lite' | 'standard' | 'heavy'
          "metric":     str,       # 'accuracy' | ... | 'all'
        }

    Factory callables signatures:
        make_loader:  Callable[[int], tuple]            -> (DataLoader, num_classes)
                       (param = input_size)
        make_model:   Callable[[int, str, str], Any]    -> model  (num_classes, model_name, tta_level)
        make_metrics: Callable[[int, str], Any]         -> metric aggregator/builder (num_classes, metric_name)
        resource_sampler: Callable[[], Any]             -> object with fields cpu_percent, ram_percent
        stop_flag:    Callable[[], bool]                -> cooperative stop

    The worker writes a CSV summary to:  {reports_root}/sweep_{sweep_id}.csv
    Row fields:
        run_id, model, input_size, tta_level, metric, value,
        accuracy, precision_macro, recall_macro, f1_macro, seen, total
    """
    def __init__(
        self,
        make_loader: Callable[[int], tuple],
        make_model: Callable[[int, str, str], Any],
        make_metrics: Callable[[int, str], Any],
        resource_sampler: Callable[[], Any],
        stop_flag: Callable[[], bool],
        reports_root: Path,
        configs: Iterable[Dict[str, Any]],
    ):
        super().__init__()
        self.signals = SweepSignals()
        self.make_loader = make_loader
        self.make_model = make_model
        self.make_metrics = make_metrics
        self.resource_sampler = resource_sampler
        self.stop_flag = stop_flag
        self.reports_root = Path(reports_root)
        self.configs = list(configs)
        self.sweep_id = str(uuid.uuid4())

    def _write_csv_header(self, fp) -> csv.DictWriter:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "run_id", "model", "input_size", "tta_level", "metric", "value",
                "accuracy", "precision_macro", "recall_macro", "f1_macro",
                "seen", "total",
            ],
        )
        writer.writeheader()
        return writer



    def run(self) -> None:
        """
        Execute a sweep over all configurations.

        This implementation is defensive about the `make_loader` callable:
        it accepts any of the following returns:
        • DataLoader
        • (DataLoader, num_classes)
        • (DataLoader, num_classes, <anything else>)

        It also guards signal emissions in the exception path to avoid
        'wrapped C/C++ object ... has been deleted' crashes if Qt already
        cleaned up the underlying QObject.
        """
        if not self.configs:
            with suppress(RuntimeError):
                self.signals.error.emit("Sweep has no configurations to run.")
            return

        try:
            self.reports_root.mkdir(parents=True, exist_ok=True)
            csv_path = self.reports_root / f"sweep_{self.sweep_id}.csv"
            done_items = 0
            total_items = len(self.configs)

            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = self._write_csv_header(fh)

                for cfg in self.configs:
                    if self.stop_flag():
                        with suppress(RuntimeError):
                            self.signals.log.emit("Sweep stopped by user.")
                        break

                    model_name = cfg["model_name"]
                    size = int(cfg["input_size"])
                    tta_level = (cfg.get("tta_level") or "off").lower()
                    metric_name = cfg["metric"]

                    # --- Flexible unpacking of make_loader(size) ---
                    ret = self.make_loader(size)
                    if isinstance(ret, tuple):
                        if len(ret) >= 2:
                            loader, num_classes = ret[0], int(ret[1])
                        else:
                            raise ValueError(
                                "make_loader must return (DataLoader, num_classes) "
                                "or at least two values."
                            )
                    else:
                        loader = ret
                        try:
                            num_classes = len(loader.dataset.class_to_idx)
                        except Exception as e:
                            raise ValueError(
                                "Could not infer num_classes from loader.dataset; "
                                "please return it from make_loader."
                            ) from e

                    model  = self.make_model(num_classes, model_name, tta_level)
                    metric = self.make_metrics(num_classes, metric_name)

                    total = len(loader.dataset)
                    seen = 0

                    for batch, targets, _paths in loader:
                        if self.stop_flag():
                            with suppress(RuntimeError):
                                self.signals.log.emit("Sweep stopped during batch loop.")
                            break

                        preds, probs = model.predict(batch)
                        metric.update(preds, targets)
                        seen += len(_paths)

                        # Resource sampling (intentionally not signaled to keep sweep concise)
                        _ = self.resource_sampler()

                    comp = metric.compute()
                    if isinstance(comp, tuple):
                        primary_value, full = comp
                        metrics_out = dict(full) if isinstance(full, dict) else {metric_name: float(primary_value)}
                        primary_key = metric_name
                        primary_val = float(primary_value)
                    else:
                        metrics_out = {k: float(v) for k, v in dict(comp).items()}
                        primary_key = "f1_macro" if "f1_macro" in metrics_out else next(iter(metrics_out), "accuracy")
                        primary_val = float(metrics_out.get(primary_key, 0.0))

                    run_id = str(uuid.uuid4())
                    payload = {
                        "run_id": run_id,
                        "model": model_name,
                        "input_size": size,
                        "tta_level": tta_level,
                        "metric": primary_key if metric_name == "all" else metric_name,
                        "value": primary_val,
                        "metrics": metrics_out,
                        "seen": seen,
                        "total": total,
                        "sweep_id": self.sweep_id,
                        "csv": str(csv_path),
                    }

                    with suppress(RuntimeError):
                        self.signals.item_done.emit(payload)

                    writer.writerow({
                        "run_id": run_id,
                        "model": model_name,
                        "input_size": size,
                        "tta_level": tta_level,
                        "metric": payload["metric"],
                        "value": primary_val,
                        "accuracy": f"{metrics_out.get('accuracy', float('nan')):.6f}" if 'accuracy' in metrics_out else "",
                        "precision_macro": f"{metrics_out.get('precision_macro', float('nan')):.6f}" if 'precision_macro' in metrics_out else "",
                        "recall_macro": f"{metrics_out.get('recall_macro', float('nan')):.6f}" if 'recall_macro' in metrics_out else "",
                        "f1_macro": f"{metrics_out.get('f1_macro', float('nan')):.6f}" if 'f1_macro' in metrics_out else "",
                        "seen": seen,
                        "total": total,
                    })
                    fh.flush()

                    done_items += 1
                    with suppress(RuntimeError):
                        self.signals.progress.emit(int(done_items * 100 / max(1, total_items)))

            with suppress(RuntimeError):
                self.signals.done.emit({
                    "sweep_id": self.sweep_id,
                    "csv": str(csv_path),
                    "total_items": total_items,
                    "done_items": done_items,
                })

        except Exception as e:
            # Avoid crashing if Qt already deleted the QObject wrapper
            with suppress(RuntimeError):
                self.signals.error.emit(str(e))

