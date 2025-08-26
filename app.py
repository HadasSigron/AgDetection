# app.py – P2 Plant Disease Eval (Step 3: full reports when 'all' + richer backbones)
from __future__ import annotations
from pathlib import Path
import uuid
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton,
    QLabel, QFileDialog, QProgressBar, QHBoxLayout, QTextEdit,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QCheckBox
)
from PyQt6.QtCore import QThreadPool

from core.config import SAMPLES, BATCH_SIZE, NUM_WORKERS, DB_PATH
from core.datasets.plantdoc_adapter import PlantDocDataset
from core.models.timm_classifier import TimmClassifier
from core.utils.resource_monitor import ResourceMonitor
from core.persistence.store import ResultStore
from core.utils.hashing import sample_key_for
from workers.eval_worker import EvalWorker
from core.reporting.reporter import Reporter  # reports: JSON/CSV/PNG

# Metrics factories
try:
    from core.metrics.classification import ClsMetrics
    HAVE_ALL = True
except Exception:
    HAVE_ALL = False
from core.metrics.single_metric import build_single_metric

# Optional Intent
try:
    from nlp_intent import IntentClassifier
except Exception:
    IntentClassifier = None


# Enriched backbones list (note: larger models need more VRAM)
TIMM_MODELS = [
    "resnet18", "resnet50",
    "efficientnet_b0", "efficientnet_v2_s",
    "convnext_tiny", "convnext_base",
    "vit_small_patch16_224", "swin_tiny_patch4_window7_224",
]
CLS_METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"] + (["all"] if HAVE_ALL else [])


class MainWindow(QWidget):
    """
    Evaluation UI with:
      - Dataset chooser
      - Advanced timm backbones
      - Metric picker (single or 'all')
      - TTA toggle (slower, often better)
      - Full reports (metrics.json, preds.csv, confusion.png) when 'all'
    """

    def __init__(self):
        super().__init__()
        self.idx_to_class: dict[int, str] = {}
        self.setWindowTitle("P2 – Plant Disease Eval")
        self.resize(1000, 740)
        self.pool = QThreadPool.globalInstance()
        self._stop = False
        self.monitor = ResourceMonitor()
        self.store = ResultStore(DB_PATH)
        self.reports = Reporter(Path("reports"))

        layout = QVBoxLayout(self)

        # Row 1: dataset folder
        h1 = QHBoxLayout()
        self.ds_label = QLabel("Dataset: not selected")
        pick_ds = QPushButton("Choose Benchmark Folder…")
        pick_ds.clicked.connect(self.on_pick_dataset)
        h1.addWidget(self.ds_label)
        h1.addWidget(pick_ds)
        layout.addLayout(h1)

        # Row 2: model + metric + TTA
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(TIMM_MODELS)
        h2.addWidget(self.model_combo)

        h2.addSpacing(20)
        h2.addWidget(QLabel("Metric:"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(CLS_METRICS)
        h2.addWidget(self.metric_combo)

        h2.addSpacing(20)
        self.tta_chk = QCheckBox("Use TTA (slower, often better)")
        self.tta_chk.setChecked(False)
        h2.addWidget(self.tta_chk)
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

        # Results table
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["metric", "value", "seen", "run_id"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl)

        # Per-sample log
        self.results = QTextEdit()
        self.results.setReadOnly(True)
        layout.addWidget(self.results)

        # Optional Intent panel
        intent_row = QHBoxLayout()
        intent_row.addWidget(QLabel("פקודת טקסט:"))
        self.intent_input = QLineEdit()
        self.intent_input.setPlaceholderText("לדוגמה: 'כמה תפוחים יש בתמונה?' או 'זיהוי חלודה בעלים'")
        intent_row.addWidget(self.intent_input)

        self.intent_btn = QPushButton("סווג")
        self.intent_btn.clicked.connect(self.on_classify_intent)
        intent_row.addWidget(self.intent_btn)

        self.intent_out = QLabel("תג: — | ביטחון: —")
        intent_row.addWidget(self.intent_out)
        layout.addLayout(intent_row)

        # Load intent classifier (optional)
        try:
            if IntentClassifier is not None:
                self.intent_clf = IntentClassifier(model_path="intent_tfidf.joblib", threshold=0.40)
            else:
                self.intent_clf = None
                self.intent_out.setText("לא נטען מסווג Intent (מודול nlp_intent לא זמין).")
        except Exception:
            self.intent_clf = None
            self.intent_out.setText("לא נמצא intent_tfidf.joblib (אמן קודם).")

        self.dataset_root: Path | None = None
        self.current_run_id: str | None = None

    # ---------- Intent ----------
    def on_classify_intent(self):
        txt = (self.intent_input.text() or "").strip()
        if not txt:
            self.intent_out.setText("תג: — | ביטחון: —  (אין טקסט)")
            return
        if self.intent_clf is None:
            self.intent_out.setText("אין מודל Intent טעון. הריצי אימון וודאי שקיים intent_tfidf.joblib.")
            return
        res = self.intent_clf.classify(txt)
        self.intent_out.setText(f"תג: {res.label} | ביטחון: {res.confidence:.2f}")

    # ---------- Dataset ----------
    def on_pick_dataset(self):
        d = QFileDialog.getExistingDirectory(self, "Select classification root (class\\n └─ images)")
        if d:
            self.dataset_root = Path(d)
            self.ds_label.setText(f"Dataset: {d}")

    def _build_idx_to_class(self, root: Path) -> dict[int, str]:
        classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
        return {i: c for i, c in enumerate(classes)}

    # ---------- Factories ----------
    def stop_flag(self) -> bool:
        return self._stop

    def loader_fn(self):
        root = self.dataset_root or SAMPLES
        loader = PlantDocDataset.make_loader(root, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
        num_classes = len(loader.dataset.class_to_idx)
        return loader, num_classes

    def model_fn(self, num_classes: int, model_name: str):
        # Use TTA flag from the UI
        return TimmClassifier(model_name=model_name, num_classes=num_classes, use_tta=self.tta_chk.isChecked())

    def metrics_fn(self, num_classes: int, metric_name: str):
        if HAVE_ALL and metric_name == "all":
            return ClsMetrics(num_classes)
        return build_single_metric(metric_name, num_classes)

    # ---------- UI helpers ----------
    def _set_metrics_table(self, metrics: dict, seen: int, run_id: str) -> None:
        self.tbl.setRowCount(0)
        for metric_name, value in metrics.items():
            r = self.tbl.rowCount()
            self.tbl.insertRow(r)
            self.tbl.setItem(r, 0, QTableWidgetItem(metric_name))
            self.tbl.setItem(r, 1, QTableWidgetItem(f"{float(value):.4f}"))
            self.tbl.setItem(r, 2, QTableWidgetItem(str(seen)))
            self.tbl.setItem(r, 3, QTableWidgetItem(run_id))

    def _set_single_row(self, metric: str, value: float, seen: int, run_id: str):
        if self.tbl.rowCount() == 0:
            self.tbl.insertRow(0)
        self.tbl.setItem(0, 0, QTableWidgetItem(metric))
        self.tbl.setItem(0, 1, QTableWidgetItem(f"{value:.4f}"))
        self.tbl.setItem(0, 2, QTableWidgetItem(str(seen)))
        self.tbl.setItem(0, 3, QTableWidgetItem(run_id))

    # ---------- run / stop ----------
    def on_run(self):
        self.results.clear()
        self._stop = False
        self.current_run_id = str(uuid.uuid4())

        model_name = self.model_combo.currentText()
        metric_name = self.metric_combo.currentText()

        root = self.dataset_root or SAMPLES
        self.idx_to_class = self._build_idx_to_class(root)

        worker = EvalWorker(
            loader_fn=self.loader_fn,
            model_fn=lambda n: self.model_fn(n, model_name),
            metrics_fn=lambda n: self.metrics_fn(n, metric_name),
            resource_sampler=self.monitor.sample,
            stop_flag=self.stop_flag,
            model_name=model_name,
            metric_name=metric_name,
        )

        worker.signals.progress.connect(self.progress.setValue)
        worker.signals.resources.connect(
            lambda d: self.res_label.setText(f"CPU: {d['cpu']:.0f}%  |  RAM: {d['ram']:.0f}%")
        )

        def on_partial(p: dict):
            lbl = self.idx_to_class.get(int(p["pred"]), str(p["pred"]))
            self.results.append(f"PARTIAL: {p['path']} → {lbl} ({p['prob']:.2f})")
            key_dict = sample_key_for(Path(p["path"]))
            key_obj = type("K", (), key_dict)()
            self.store.upsert_sample(
                run_id=self.current_run_id,
                key=key_obj,
                pred_class=int(p["pred"]),
                prob=float(p["prob"]),
            )
        worker.signals.partial.connect(on_partial)

        def on_done(m: dict):
            run_id = m.get("run_id", self.current_run_id)
            metrics = m.get("metrics", None)

            # Table render
            if isinstance(metrics, dict) and metrics:
                self._set_metrics_table(metrics, m.get("seen", 0), run_id)
            else:
                self._set_single_row(m.get("metric", "metric"),
                                     float(m.get("value", 0.0)),
                                     m.get("seen", 0),
                                     run_id)

            # Persist compact summary (SQLite)
            meta = {
                "dataset_root": str(self.dataset_root or SAMPLES),
                "model_name": model_name,
                "metric_name": m.get("metric", metric_name),
                "seen": m.get("seen", 0),
                "total": m.get("total", 0),
                "classes": m.get("classes", {}),
            }
            self.store.save_summary(run_id=run_id, meta=meta, metrics=metrics or {})

            # Reports (when 'all' we also have targets/preds/class_names/rows)
            try:
                self.reports.save_metrics(run_id, m)  # always save a JSON summary
                if isinstance(m.get("rows"), list) and m["rows"]:
                    self.reports.save_predictions(run_id, m["rows"])
                if all(k in m for k in ("targets", "preds", "class_names")) and m["targets"] and m["preds"]:
                    self.reports.save_confmat(run_id, m["targets"], m["preds"], m["class_names"])
                self.results.append(f"📑 Saved reports to ./reports/{run_id}_*. (CSV/JSON/PNG)")
            except Exception as exc:
                self.results.append(f"(report not saved: {exc})")

            self.results.append(
                f"\nDONE: {m.get('metric', metric_name)}={float(m.get('value', 0.0)):.4f}  "
                f"(seen {m.get('seen',0)}/{m.get('total',0)})"
            )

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
