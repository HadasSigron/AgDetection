# app.py – P2 Plant Disease Eval (adds Auto-Sweep Runner)
from __future__ import annotations
from pathlib import Path
import uuid
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton,
    QLabel, QFileDialog, QProgressBar, QHBoxLayout, QTextEdit,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit
)
from PyQt6.QtCore import QThreadPool

from core.config import SAMPLES, BATCH_SIZE, NUM_WORKERS, DB_PATH
from core.datasets.plantdoc_adapter import PlantDocDataset
from core.models.timm_classifier import TimmClassifier
from core.utils.resource_monitor import ResourceMonitor
from core.persistence.store import ResultStore
from core.utils.hashing import sample_key_for
from workers.eval_worker import EvalWorker
from workers.sweep_worker import SweepWorker
from core.reporting.reporter import Reporter

# Metrics factories (support 'all' when available)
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


# Advanced backbones
TIMM_MODELS = [
    "resnet18", "resnet50",
    "efficientnet_b0", "efficientnet_v2_s",
    "convnext_tiny", "convnext_base",
    "vit_small_patch16_224", "swin_tiny_patch4_window7_224",
]
# Sizes & TTA
INPUT_SIZES = [224, 256, 320, 384, 448]
TTA_LEVELS  = ["off", "lite", "standard", "heavy"]
# Metrics
CLS_METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"] + (["all"] if HAVE_ALL else [])
# Sweep presets
SWEEP_PRESETS = ["Quick", "Full"]


class MainWindow(QWidget):
    """
    Evaluation UI with:
      - Single-run controls (model, metric, input size, TTA)
      - Auto-Sweep controls (preset + button) – optional
      - Progress/resource indicators and per-sample log
      - Reports saved via Reporter (when applicable)
    """

    def __init__(self):
        super().__init__()
        self.idx_to_class: dict[int, str] = {}
        self.setWindowTitle("P2 – Plant Disease Eval")
        self.resize(1120, 800)
        self.pool = QThreadPool.globalInstance()
        self._stop = False
        self.monitor = ResourceMonitor()
        self.store = ResultStore(DB_PATH)
        self.reports = Reporter(Path("reports"))

        layout = QVBoxLayout(self)

        # Row 1: dataset
        h1 = QHBoxLayout()
        self.ds_label = QLabel("Dataset: not selected")
        pick_ds = QPushButton("Choose Benchmark Folder…")
        pick_ds.clicked.connect(self.on_pick_dataset)
        h1.addWidget(self.ds_label)
        h1.addWidget(pick_ds)
        layout.addLayout(h1)

        # Row 2: single-run controls
        h2 = QHBoxLayout()

        h2.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(TIMM_MODELS)
        h2.addWidget(self.model_combo)

        h2.addSpacing(12)
        h2.addWidget(QLabel("Metric:"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(CLS_METRICS)
        h2.addWidget(self.metric_combo)

        h2.addSpacing(12)
        h2.addWidget(QLabel("Input size:"))
        self.size_combo = QComboBox()
        self.size_combo.addItems([str(s) for s in INPUT_SIZES])
        self.size_combo.setCurrentText("224")
        h2.addWidget(self.size_combo)

        h2.addSpacing(12)
        h2.addWidget(QLabel("TTA:"))
        self.tta_combo = QComboBox()
        self.tta_combo.addItems([t.title() for t in TTA_LEVELS])  # Off/Lite/Standard/Heavy
        self.tta_combo.setCurrentText("Off")
        h2.addWidget(self.tta_combo)

        layout.addLayout(h2)

        # Row 3: run/stop
        h3 = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.stop_btn = QPushButton("Stop")
        self.run_btn.clicked.connect(self.on_run)
        self.stop_btn.clicked.connect(self.on_stop)
        h3.addWidget(self.run_btn)
        h3.addWidget(self.stop_btn)
        layout.addLayout(h3)

        # Row 4: sweep controls
        h4 = QHBoxLayout()
        h4.addWidget(QLabel("Sweep preset:"))
        self.sweep_preset = QComboBox()
        self.sweep_preset.addItems(SWEEP_PRESETS)
        self.sweep_preset.setCurrentText("Quick")
        h4.addWidget(self.sweep_preset)

        self.sweep_btn = QPushButton("Run Sweep")
        self.sweep_btn.clicked.connect(self.on_run_sweep)
        h4.addWidget(self.sweep_btn)

        layout.addLayout(h4)

        # Progress + resource usage (shared)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        self.res_label = QLabel("CPU: ---%  |  RAM: ---%")
        layout.addWidget(self.res_label)

        # Results table (single run)
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["metric", "value", "seen", "run_id"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl)

        # Log pane (single + sweep messages)
        self.results = QTextEdit()
        self.results.setReadOnly(True)
        layout.addWidget(self.results)

        # Optional intent panel
        intent_row = QHBoxLayout()
        intent_row.addWidget(QLabel("Text intent:"))
        self.intent_input = QLineEdit()
        self.intent_input.setPlaceholderText("e.g., 'Count ripe apples' or 'Leaf rust detection'")
        intent_row.addWidget(self.intent_input)
        self.intent_btn = QPushButton("Classify")
        self.intent_btn.clicked.connect(self.on_classify_intent)
        intent_row.addWidget(self.intent_btn)
        self.intent_out = QLabel("Tag: — | Conf: —")
        intent_row.addWidget(self.intent_out)
        layout.addLayout(intent_row)

        # Load intent model (optional)
        try:
            if IntentClassifier is not None:
                self.intent_clf = IntentClassifier(model_path="intent_tfidf.joblib", threshold=0.40)
            else:
                self.intent_clf = None
                self.intent_out.setText("Intent classifier module not available.")
        except Exception:
            self.intent_clf = None
            self.intent_out.setText("intent_tfidf.joblib missing. Train it first.")

        self.dataset_root: Path | None = None
        self.current_run_id: str | None = None

    # ---------- intent ----------
    def on_classify_intent(self):
        txt = (self.intent_input.text() or "").strip()
        if not txt:
            self.intent_out.setText("Tag: — | Conf: —  (empty)")
            return
        if self.intent_clf is None:
            self.intent_out.setText("No intent model loaded.")
            return
        res = self.intent_clf.classify(txt)
        self.intent_out.setText(f"Tag: {res.label} | Conf: {res.confidence:.2f}")

    # ---------- dataset ----------
    def on_pick_dataset(self):
        d = QFileDialog.getExistingDirectory(self, "Select classification root (class\\n └─ images)")
        if d:
            self.dataset_root = Path(d)
            self.ds_label.setText(f"Dataset: {d}")

    def _build_idx_to_class(self, root: Path) -> dict[int, str]:
        classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
        return {i: c for i, c in enumerate(classes)}

    # ---------- factories ----------
    def stop_flag(self) -> bool:
        return self._stop

    def loader_fn(self):
        root = self.dataset_root or SAMPLES
        loader = PlantDocDataset.make_loader(
            root,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            size=int(self.size_combo.currentText()),
        )
        num_classes = len(loader.dataset.class_to_idx)
        return loader, num_classes

    def model_fn(self, num_classes: int, model_name: str):
        level = self.tta_combo.currentText().strip().lower()  # 'off'|'lite'|'standard'|'heavy'
        return TimmClassifier(
            model_name=model_name,
            num_classes=num_classes,
            use_tta=(level != "off"),
            tta_level=level,
        )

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

    # ---------- single run ----------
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

            if isinstance(metrics, dict) and metrics:
                self._set_metrics_table(metrics, m.get("seen", 0), run_id)
            else:
                self._set_single_row(m.get("metric", "metric"),
                                     float(m.get("value", 0.0)),
                                     m.get("seen", 0),
                                     run_id)

            meta = {
                "dataset_root": str(self.dataset_root or SAMPLES),
                "model_name": model_name,
                "metric_name": m.get("metric", metric_name),
                "seen": m.get("seen", 0),
                "total": m.get("total", 0),
                "classes": m.get("classes", {}),
            }
            self.store.save_summary(run_id=run_id, meta=meta, metrics=metrics or {})

            try:
                self.reports.save_metrics(run_id, m)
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

    # ---------- sweep ----------
    def _build_sweep_configs(self) -> list[dict]:
        """
        Build a list of configuration dicts according to the selected preset.
        The metric used is the one currently selected in the Metric combo.
        """
        preset = self.sweep_preset.currentText().lower()
        metric_name = self.metric_combo.currentText()

        if preset == "quick":
            models = ["resnet18", "efficientnet_b0", "convnext_tiny"]
            sizes  = [224, 320]
            ttas   = ["off", "standard"]
        else:  # "full"
            models = TIMM_MODELS
            sizes  = INPUT_SIZES
            ttas   = ["off", "lite", "standard"]

        cfgs = []
        for m in models:
            for s in sizes:
                for t in ttas:
                    cfgs.append({
                        "model_name": m,
                        "input_size": int(s),
                        "tta_level":  t,
                        "metric":     metric_name,  # can be 'all'
                    })
        return cfgs

    def on_run_sweep(self):
        """
        Start a background *sweep* across multiple configurations.
        The single-run UI remains unchanged; this is purely optional.
        """
        self._stop = False
        configs = self._build_sweep_configs()
        reports_root = Path("reports")

        # Factories specialized for the sweep (they accept per-config params)
        def make_loader(size: int):
            root = self.dataset_root or SAMPLES
            loader = PlantDocDataset.make_loader(
                root,
                batch_size=BATCH_SIZE,
                num_workers=NUM_WORKERS,
                size=int(size),
            )
            num_classes = len(loader.dataset.class_to_idx)
            return loader, num_classes

        def make_model(num_classes: int, model_name: str, tta_level: str):
            return TimmClassifier(
                model_name=model_name,
                num_classes=num_classes,
                use_tta=(tta_level != "off"),
                tta_level=tta_level,
            )

        def make_metrics(num_classes: int, metric_name: str):
            if HAVE_ALL and metric_name == "all":
                return ClsMetrics(num_classes)
            return build_single_metric(metric_name, num_classes)

        worker = SweepWorker(
            make_loader=make_loader,
            make_model=make_model,
            make_metrics=make_metrics,
            resource_sampler=self.monitor.sample,
            stop_flag=self.stop_flag,
            reports_root=reports_root,
            configs=configs,
        )

        # Bind sweep signals
        worker.signals.progress.connect(self.progress.setValue)
        worker.signals.log.connect(lambda msg: self.results.append(msg))
        worker.signals.error.connect(lambda e: self.results.append(f"SWEEP ERROR: {e}"))

        def on_item_done(payload: dict):
            # Append a compact line per finished configuration
            self.results.append(
                f"[SWEEP] {payload['model']} | size={payload['input_size']} | "
                f"tta={payload['tta_level']} | {payload['metric']}={payload['value']:.4f}"
            )

        worker.signals.item_done.connect(on_item_done)

        def on_done(info: dict):
            self.results.append(
                f"\nSWEEP DONE: {info['done_items']}/{info['total_items']} configurations.\n"
                f"Summary CSV: {info['csv']}"
            )

        worker.signals.done.connect(on_done)

        self.pool.start(worker)


if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    w = MainWindow()
    w.move(120, 120)
    w.show()
    sys.exit(app.exec())
