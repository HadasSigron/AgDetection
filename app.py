# app.py – P2 Plant Disease Eval (with model/metric pickers, SQLite partials, metrics table)
from __future__ import annotations
from pathlib import Path
import uuid
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton,
    QLabel, QFileDialog, QProgressBar, QHBoxLayout, QTextEdit,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView
)
from PyQt6.QtCore import QThreadPool

from core.config import SAMPLES, BATCH_SIZE, NUM_WORKERS, DB_PATH
from core.datasets.plantdoc_adapter import PlantDocDataset
from core.models.timm_classifier import TimmClassifier
from core.metrics.single_metric import build_single_metric
from core.utils.resource_monitor import ResourceMonitor
from core.persistence.store import ResultStore
from core.utils.hashing import sample_key_for
from workers.eval_worker import EvalWorker


TIMM_MODELS = ["resnet18", "resnet50", "efficientnet_b0", "convnext_tiny"]
CLS_METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("P2 – Plant Disease Eval")
        self.resize(980, 720)
        self.pool = QThreadPool.globalInstance()
        self._stop = False
        self.monitor = ResourceMonitor()
        self.store = ResultStore(DB_PATH)  # ← SQLite store

        layout = QVBoxLayout(self)

        # Row 1: dataset folder
        h1 = QHBoxLayout()
        self.ds_label = QLabel("Dataset: not selected")
        pick_ds = QPushButton("Choose Benchmark Folder…")
        pick_ds.clicked.connect(self.on_pick_dataset)
        h1.addWidget(self.ds_label)
        h1.addWidget(pick_ds)
        layout.addLayout(h1)

        # Row 2: model + metric pickers
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(TIMM_MODELS)
        h2.addWidget(self.model_combo)

        h2.addSpacing(20)
        h2.addWidget(QLabel("Metric (single):"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(CLS_METRICS)
        h2.addWidget(self.metric_combo)
        layout.addLayout(h2)

        # Row 3: controls
        h3 = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.stop_btn = QPushButton("Stop")
        self.run_btn.clicked.connect(self.on_run)
        self.stop_btn.clicked.connect(self.on_stop)
        h3.addWidget(self.run_btn)
        h3.addWidget(self.stop_btn)
        layout.addLayout(h3)

        # Progress + resource usage
        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        self.res_label = QLabel("CPU: ---%  |  RAM: ---%")
        layout.addWidget(self.res_label)

        # Results table (final/rolling metric)
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["metric", "value", "seen", "run_id"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl)

        # Per-sample partials (log)
        self.results = QTextEdit()
        self.results.setReadOnly(True)
        layout.addWidget(self.results)

        self.dataset_root: Path | None = None
        self.current_run_id: str | None = None

    # ---------- helpers ----------
    def on_pick_dataset(self):
        d = QFileDialog.getExistingDirectory(
            self,
            "Select classification root (class\\n └─ images)"
        )
        if d:
            self.dataset_root = Path(d)
            self.ds_label.setText(f"Dataset: {d}")

    def stop_flag(self):
        return self._stop

    def loader_fn(self):
        root = self.dataset_root or SAMPLES
        loader = PlantDocDataset.make_loader(
            root, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
        )
        num_classes = len(loader.dataset.class_to_idx)
        return loader, num_classes

    def model_fn(self, num_classes: int, model_name: str):
        return TimmClassifier(model_name=model_name, num_classes=num_classes)

    def metrics_fn(self, num_classes: int, metric_name: str):
        # Build exactly ONE metric object
        return build_single_metric(metric_name, num_classes)

    # ---------- UI updates ----------
    def _set_metric_row(self, metric: str, value: float, seen: int, run_id: str):
        # keep 1 row per run (or add/replace first row)
        if self.tbl.rowCount() == 0:
            self.tbl.insertRow(0)
        self.tbl.setItem(0, 0, QTableWidgetItem(metric))
        self.tbl.setItem(0, 1, QTableWidgetItem(f"{value:.4f}"))
        self.tbl.setItem(0, 2, QTableWidgetItem(str(seen)))
        self.tbl.setItem(0, 3, QTableWidgetItem(run_id))

    # ---------- run / stop ----------
    def on_run(self):
        self._stop = False
        self.current_run_id = str(uuid.uuid4())
        model_name = self.model_combo.currentText()
        metric_name = self.metric_combo.currentText()

        worker = EvalWorker(
            loader_fn=self.loader_fn,
            model_fn=lambda n: self.model_fn(n, model_name),
            metrics_fn=lambda n: self.metrics_fn(n, metric_name),
            resource_sampler=self.monitor.sample,
            stop_flag=self.stop_flag,
            model_name=model_name,
            metric_name=metric_name,
        )

        # Signals
        worker.signals.progress.connect(self.progress.setValue)
        worker.signals.resources.connect(
            lambda d: self.res_label.setText(
                f"CPU: {d['cpu']:.0f}%  |  RAM: {d['ram']:.0f}%"
            )
        )

        # Save partials to SQLite and append to log
        def on_partial(p):
            self.results.append(
                f"PARTIAL: {p['path']} → {p['pred_label']} ({p['prob']:.2f})"
            )
            # persist
            key = sample_key_for(Path(p["path"]))
            self.store.upsert_sample(run_id=p["run_id"],
                                     key=type("K", (), key)(),  # small trick to adapt dict to dataclass-like
                                     pred_class=int(p["pred"]),
                                     prob=float(p["prob"]))

        worker.signals.partial.connect(on_partial)

        # Final metrics (also when stopped)
        def on_done(m):
            # m = {'run_id': ..., 'metric': 'accuracy', 'value': 0.87, 'seen': N, 'total': M, 'metrics': {...}, 'classes': {...}}
            self._set_metric_row(m["metric"], m["value"], m["seen"], m["run_id"])
            meta = {
                "dataset_root": str(self.dataset_root or SAMPLES),
                "model_name": model_name,
                "metric_name": metric_name,
                "seen": m["seen"],
                "total": m["total"],
                "classes": m.get("classes", {}),
            }
            self.store.save_summary(run_id=m["run_id"], meta=meta, metrics=m.get("metrics", { }))
            self.results.append(f"\nDONE: {metric_name}={m['value']:.4f}  (seen {m['seen']}/{m['total']})")

        worker.signals.done.connect(on_done)
        worker.signals.error.connect(lambda e: self.results.append(f"ERROR: {e}"))

        self.pool.start(worker)

    def on_stop(self):
        self._stop = True


if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    w = MainWindow()
    w.move(120, 120)
    w.show()
    sys.exit(app.exec())
