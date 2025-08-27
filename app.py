# =============================================================
# app.py – P2 Plant Disease Eval (Offline HuggingFace NLI Intent)
# =============================================================
"""
PyQt6 evaluation UI for plant disease classification.

Features:
  • Single-run evaluation (timm backbones, optional TTA)
  • Sweep across model/size/TTA presets
  • Live CPU/RAM monitor
  • SQLite persistence + CSV/JSON/PNG reports
  • Offline HuggingFace **NLI zero-shot** intent classification
    (uses downloaded model files only, no internet required)
"""

from __future__ import annotations
import os, uuid
from pathlib import Path
from typing import Dict, Optional, Sequence, Union, List

from PyQt6.QtCore import QThreadPool, QObject, QRunnable, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton,
    QLabel, QFileDialog, QProgressBar, QHBoxLayout, QTextEdit,
    QComboBox, QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit
)

# ─────────── Core project imports ─────────────────────────────
from core.config import SAMPLES, BATCH_SIZE, NUM_WORKERS, DB_PATH
from core.datasets.plantdoc_adapter import PlantDocDataset
from core.models.timm_classifier import TimmClassifier
from core.utils.resource_monitor import ResourceMonitor
from core.persistence.store import ResultStore
from core.utils.hashing import sample_key_for
from workers.eval_worker import EvalWorker
from workers.sweep_worker import SweepWorker
from core.reporting.reporter import Reporter
from core.config import INTENT_MODEL_DIR 
from pathlib import Path
# ─────────── Metrics ──────────
try:
    from core.metrics.classification import ClsMetrics
    HAVE_ALL = True
except Exception:
    HAVE_ALL = False

from core.metrics.single_metric import build_single_metric

# ─────────── HuggingFace Offline NLI Intent ──────────
from hf_intent import HFLocalIntentClassifier, IntentResult, LabelSpec


# =============================================================
# Background worker for offline NLI intent
# =============================================================
class IntentSignals(QObject):
    """Signals for the background intent worker."""
    started = pyqtSignal(str)
    success = pyqtSignal(str, float)
    error = pyqtSignal(str)

class HFIntentWorker(QRunnable):
    """
    Runs HuggingFace NLI-based zero-shot intent classification offline in the background.

    IMPORTANT:
    • Pass label candidates via `label_specs` (supports List[LabelSpec] or List[str]).
      Do NOT pass `labels` or `template` to the classifier (these are not part of its API).
    """
    def __init__(
        self,
        text: str,
        model_dir: str,
        label_specs: Union[Sequence[LabelSpec], Sequence[str]],
        threshold: float = 0.45,
        batch_size: int = 8,
        max_length: int = 256,
    ):
        super().__init__()
        self.text = text
        self.model_dir = model_dir
        self.label_specs = list(label_specs)
        self.threshold = float(threshold)
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.signals = IntentSignals()

    @pyqtSlot()
    def run(self) -> None:
        try:
            self.signals.started.emit("Classifying (offline NLI zero-shot)…")
            clf = HFLocalIntentClassifier(
                model_dir=self.model_dir,
                label_specs=self.label_specs,  # ← correct argument name
                threshold=self.threshold,
                batch_size=self.batch_size,
                max_length=self.max_length,
            )
            res: IntentResult = clf.classify(self.text)
            self.signals.success.emit(res.label, float(res.confidence))
        except Exception as exc:
            self.signals.error.emit(str(exc))


# =============================================================
# UI constants
# =============================================================
TIMM_MODELS = [
    "resnet18", "resnet50",
    "efficientnet_b0", "efficientnet_v2_s",
    "convnext_tiny", "convnext_base",
    "vit_small_patch16_224", "swin_tiny_patch4_window7_224",
]
INPUT_SIZES = [224, 256, 320, 384, 448]
TTA_LEVELS  = ["off", "lite", "standard", "heavy"]
CLS_METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"] + (["all"] if HAVE_ALL else [])
SWEEP_PRESETS = ["Quick", "Full"]

# Clear, separable labels for NLI zero-shot
# Intent label specs tuned for NLI zero-shot robustness.
# The templates are phrased as direct hypotheses that should be ENTAILED
# by real user requests. We add multiple paraphrases that explicitly cover
# "detect / count / assess" to reduce brittleness.

INTENT_SPECS: List[LabelSpec] = [
    LabelSpec(
        name="P1 — Weed detection",
        templates=[
            "This request is about weed detection in fields.",
            "The user wants to identify weeds in crop images.",
            "The task is to find and map weeds.",
            "The text asks to detect or segment weeds.",
        ],
        keywords=["weed", "weeds", "herbicide", "invasive"]
    ),
    LabelSpec(
        name="P2 — Plant disease",
        templates=[
            "This request is about plant disease detection.",
            "The user wants to diagnose plant leaf diseases.",
            "The task is to identify symptoms like rust, blight, or mildew on leaves.",
            "The text asks to detect plant pathogens or leaf spots.",
        ],
        keywords=["disease", "blight", "rust", "mildew", "pathogen", "leaf spot", "infection", "lesion"]
    ),
    LabelSpec(
        name="P3 — Fruit (detection/counting/maturity/defects)",
        templates=[
            "This request is about fruit analysis in an image.",
            "The user asks to count fruits in the picture.",
            "The task is to detect fruits and estimate their number.",
            "The text asks to assess fruit maturity or ripeness.",
            "This is about detecting fruit defects or quality issues.",
            "The user wants fruit counting or detection.",
        ],
        keywords=[
            "fruit", "fruits", "apple", "apples", "banana", "bananas", "tomato", "tomatoes",
            "orange", "oranges", "mango", "mangoes", "grape", "grapes",
            "berry", "berries", "ripeness", "ripe", "maturity", "count", "counting"
        ]
    ),
    LabelSpec(
        name="P4 — Low-altitude drone imagery (UAV; not satellites)",
        templates=[
            "This request concerns low-altitude drone imagery.",
            "The user wants analysis on UAV images.",
            "The task involves aerial images from drones (not satellites).",
        ],
        keywords=["drone", "uav", "quadcopter", "mavic", "phantom", "aerial", "low-altitude"]
    ),
    LabelSpec(
        name="satellite imagery",
        templates=[
            "This request concerns satellite imagery.",
            "The user wants analysis on satellite images (not low-altitude drones).",
        ],
        keywords=["satellite", "sentinel", "landsat", "worldview", "planet"]
    ),
    LabelSpec(
        name="other",
        templates=[
            "The user request is unrelated to the project tasks.",
            "This is about something else (other)."
        ],
        keywords=[]
    ),
]


# =============================================================
# Main Window
# =============================================================
class MainWindow(QWidget):
    """Main PyQt6 window: runs single evals, sweeps, and intent classification."""
    def __init__(self) -> None:
        super().__init__()
        self.idx_to_class: Dict[int, str] = {}
        self.setWindowTitle("P2 – Plant Disease Eval (Offline HF NLI Intent)")
        self.resize(1120, 800)

        # Infra
        self.pool = QThreadPool.globalInstance()
        self._stop = False
        self.monitor = ResourceMonitor()
        self.store = ResultStore(DB_PATH)
        self.reports = Reporter(Path("reports"))

        layout = QVBoxLayout(self)

        # ───────── Dataset row ─────────
        h1 = QHBoxLayout()
        self.ds_label = QLabel("Dataset: not selected")
        pick_ds = QPushButton("Choose Benchmark Folder…")
        pick_ds.clicked.connect(self.on_pick_dataset)
        h1.addWidget(self.ds_label)
        h1.addWidget(pick_ds)
        layout.addLayout(h1)

        # ───────── Controls ─────────
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox(); self.model_combo.addItems(TIMM_MODELS); h2.addWidget(self.model_combo)

        h2.addSpacing(12)
        h2.addWidget(QLabel("Metric:"))
        self.metric_combo = QComboBox(); self.metric_combo.addItems(CLS_METRICS); h2.addWidget(self.metric_combo)

        h2.addSpacing(12)
        h2.addWidget(QLabel("Input size:"))
        self.size_combo = QComboBox(); self.size_combo.addItems([str(s) for s in INPUT_SIZES]); self.size_combo.setCurrentText("224")
        h2.addWidget(self.size_combo)

        h2.addSpacing(12)
        h2.addWidget(QLabel("TTA:"))
        self.tta_combo = QComboBox(); self.tta_combo.addItems([t.title() for t in TTA_LEVELS]); self.tta_combo.setCurrentText("Off")
        h2.addWidget(self.tta_combo)

        layout.addLayout(h2)

        # ───────── Run/Stop ─────────
        h3 = QHBoxLayout()
        self.run_btn = QPushButton("Run"); self.run_btn.clicked.connect(self.on_run)
        self.stop_btn = QPushButton("Stop"); self.stop_btn.clicked.connect(self.on_stop)
        h3.addWidget(self.run_btn); h3.addWidget(self.stop_btn)
        layout.addLayout(h3)

        # ───────── Sweep controls ─────────
        h4 = QHBoxLayout()
        h4.addWidget(QLabel("Sweep preset:"))
        self.sweep_preset = QComboBox(); self.sweep_preset.addItems(SWEEP_PRESETS); self.sweep_preset.setCurrentText("Quick")
        h4.addWidget(self.sweep_preset)
        self.sweep_btn = QPushButton("Run Sweep"); self.sweep_btn.clicked.connect(self.on_run_sweep); h4.addWidget(self.sweep_btn)
        layout.addLayout(h4)

        # ───────── Progress + resources ─────────
        self.progress = QProgressBar(); layout.addWidget(self.progress)
        self.res_label = QLabel("CPU: ---%  |  RAM: ---%"); layout.addWidget(self.res_label)

        # ───────── Results table ─────────
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["metric", "value", "seen", "run_id"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.tbl)

        # ───────── Log pane ─────────
        self.results = QTextEdit(); self.results.setReadOnly(True); layout.addWidget(self.results)

        # ───────── Intent row ─────────
        intent_row = QHBoxLayout()
        intent_row.addWidget(QLabel("Text intent:"))
        self.intent_input = QLineEdit(); self.intent_input.setPlaceholderText("e.g., 'Give me a satellite image.'")
        intent_row.addWidget(self.intent_input)
        self.intent_btn = QPushButton("Classify (HF Offline NLI)"); self.intent_btn.clicked.connect(self.on_classify_intent)
        intent_row.addWidget(self.intent_btn)
        self.intent_out = QLabel("Intent: local HuggingFace NLI model (offline).")
        intent_row.addWidget(self.intent_out)
        layout.addLayout(intent_row)

        # Runtime
        self.dataset_root: Optional[Path] = None
        self.current_run_id: Optional[str] = None

    # =========================================================
    # Intent
    # =========================================================
    def on_classify_intent(self) -> None:
        """Trigger offline zero-shot intent classification via background worker."""
        txt = (self.intent_input.text() or "").strip()
        if not txt:
            self.intent_out.setText("Tag: — | Conf: — (empty)")
            return

        model_dir = str(INTENT_MODEL_DIR)
        if not Path(model_dir).exists():
            self.intent_out.setText("Intent: model folder not found (offline).")
            self.results.append(f"[INTENT] ERROR: model_dir does not exist: {model_dir}")
            return

        worker = HFIntentWorker(
            text=txt,
            model_dir=model_dir,
            label_specs=INTENT_SPECS,
            threshold=0.50,
            batch_size=8,
            max_length=256,
        )
        worker.signals.started.connect(self._intent_status)
        worker.signals.success.connect(self._intent_success)
        worker.signals.error.connect(self._intent_error)
        self.pool.start(worker)

    @pyqtSlot(str)
    def _intent_status(self, msg: str) -> None:
        self.intent_out.setText(msg)
        self.results.append(f"[INTENT] {msg}")

    @pyqtSlot(str, float)
    def _intent_success(self, label: str, conf: float) -> None:
        self.intent_out.setText(f"Tag: {label} | Conf: {conf:.2f}")
        self.results.append(f"[INTENT] {label} ({conf:.2f}) [offline NLI]")

    @pyqtSlot(str)
    def _intent_error(self, err: str) -> None:
        self.intent_out.setText("Intent: ERROR (offline)")
        self.results.append(f"[INTENT] ERROR (offline): {err}")

    # =========================================================
    # Dataset / Single-run / Sweep
    # =========================================================
    def on_pick_dataset(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select classification root (class\\n └─ images)")
        if d:
            self.dataset_root = Path(d)
            self.ds_label.setText(f"Dataset: {d}")

    def _build_idx_to_class(self, root: Path) -> dict[int, str]:
        classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
        return {i: c for i, c in enumerate(classes)}

    def stop_flag(self) -> bool:
        return self._stop

    def loader_fn(self):
        root = self.dataset_root or SAMPLES
        loader = PlantDocDataset.make_loader(root, batch_size=BATCH_SIZE,
                                             num_workers=NUM_WORKERS, size=int(self.size_combo.currentText()))
        return loader, len(loader.dataset.class_to_idx)

    def model_fn(self, num_classes: int, model_name: str):
        level = self.tta_combo.currentText().strip().lower()
        return TimmClassifier(model_name=model_name, num_classes=num_classes,
                              use_tta=(level != "off"), tta_level=level)

    def metrics_fn(self, num_classes: int, metric_name: str):
        if HAVE_ALL and metric_name == "all":
            return ClsMetrics(num_classes)
        return build_single_metric(metric_name, num_classes)

    def _set_metrics_table(self, metrics: dict, seen: int, run_id: str) -> None:
        self.tbl.setRowCount(0)
        for m, v in metrics.items():
            r = self.tbl.rowCount()
            self.tbl.insertRow(r)
            self.tbl.setItem(r, 0, QTableWidgetItem(m))
            self.tbl.setItem(r, 1, QTableWidgetItem(f"{float(v):.4f}"))
            self.tbl.setItem(r, 2, QTableWidgetItem(str(seen)))
            self.tbl.setItem(r, 3, QTableWidgetItem(run_id))

    def _set_single_row(self, metric: str, value: float, seen: int, run_id: str) -> None:
        if self.tbl.rowCount() == 0:
            self.tbl.insertRow(0)
        self.tbl.setItem(0, 0, QTableWidgetItem(metric))
        self.tbl.setItem(0, 1, QTableWidgetItem(f"{value:.4f}"))
        self.tbl.setItem(0, 2, QTableWidgetItem(str(seen)))
        self.tbl.setItem(0, 3, QTableWidgetItem(run_id))
    def on_run(self) -> None:
        self.results.clear()
        self._stop = False
        self.current_run_id = str(uuid.uuid4())

        model_name, metric_name = self.model_combo.currentText(), self.metric_combo.currentText()
        root = self.dataset_root or SAMPLES
        self.idx_to_class = self._build_idx_to_class(root)

        worker = EvalWorker(
            loader_fn=self.loader_fn,
            model_fn=lambda n: self.model_fn(n, model_name),
            metrics_fn=lambda n: self.metrics_fn(n, metric_name),
            resource_sampler=self.monitor.sample,
            stop_flag=self.stop_flag,
            model_name=model_name,
            metric_name=metric_name
        )

        worker.signals.progress.connect(self.progress.setValue)
        worker.signals.resources.connect(
            lambda d: self.res_label.setText(f"CPU: {d['cpu']:.0f}%  |  RAM: {d['ram']:.0f}%")
        )

        # ------- partial: log + save per-sample to SQLite -------
        from core.persistence.store import SampleKey
        from core.utils.hashing import sample_key_for
        from pathlib import Path

        def on_partial(p: dict):
            lbl = self.idx_to_class.get(int(p['pred']), str(p['pred']))
            self.results.append(f"PARTIAL: {p['path']} → {lbl} ({p['prob']:.2f})")
            try:
                key = SampleKey(**sample_key_for(Path(p["path"])))
                self.store.upsert_sample(
                    run_id=self.current_run_id,
                    key=key,
                    pred_class=int(p["pred"]),
                    prob=float(p["prob"]),
                )
            except Exception as exc:
                self.results.append(f"(partial not saved: {exc})")

        worker.signals.partial.connect(on_partial)

        # ------- done: update table + save summary + write reports -------
        def on_done(m: dict):
            # 1) UI table
            if m.get("metric") == "all":
                # multi-metrics → fill whole table
                self._set_metrics_table(m.get("metrics", {}), int(m.get("seen", 0)), m.get("run_id", self.current_run_id))
            else:
                # single metric → single row
                self._set_single_row(
                    str(m.get("metric", metric_name)),
                    float(m.get("value", 0.0)),
                    int(m.get("seen", 0)),
                    m.get("run_id", self.current_run_id)
                )

            # 2) log
            self.results.append(f"\nDONE: {m.get('metric', metric_name)}={float(m.get('value',0.0)):.4f}")

            # 3) persist summary
            meta = {
                "dataset_root": str(root),
                "model_name": model_name,
                "metric_name": metric_name,
                "seen": int(m.get("seen", 0)),
                "total": int(m.get("total", 0)),
                "classes": m.get("classes", {}),
            }
            try:
                self.store.save_summary(run_id=self.current_run_id, meta=meta, metrics=m.get("metrics", {}))
            except Exception as exc:
                self.results.append(f"(summary not saved: {exc})")

            # 4) reports (CSV/JSON/PNG) – מייצר metrics.json, predictions.csv, confmat.png
            try:
                self.reports.save_metrics(self.current_run_id, m)
                if "rows" in m and isinstance(m["rows"], list):
                    self.reports.save_predictions(self.current_run_id, m["rows"])
                if all(k in m for k in ("targets", "preds", "class_names")):
                    self.reports.save_confmat(self.current_run_id, m["targets"], m["preds"], m["class_names"])
                self.results.append(f"📑 Saved reports to ./reports/{self.current_run_id}_*")
            except Exception as exc:
                self.results.append(f"(report not saved: {exc})")

        worker.signals.done.connect(on_done)

        worker.signals.error.connect(lambda e: self.results.append(f"ERROR: {e}"))
        self.pool.start(worker)


    def on_stop(self) -> None:
        self._stop = True

    def _build_sweep_configs(self) -> list[dict]:
        preset, metric = self.sweep_preset.currentText().lower(), self.metric_combo.currentText()
        if preset == "quick":
            models, sizes, ttas = ["resnet18", "efficientnet_b0", "convnext_tiny"], [224, 320], ["off", "standard"]
        else:
            models, sizes, ttas = TIMM_MODELS, INPUT_SIZES, ["off", "lite", "standard"]
        return [
            {"model_name": m, "input_size": int(s), "tta_level": t, "metric": metric}
            for m in models for s in sizes for t in ttas
        ]

    def on_run_sweep(self) -> None:
        self._stop = False
        configs = self._build_sweep_configs()
        reports_root = Path("reports")
        worker = SweepWorker(
            make_loader=lambda s: PlantDocDataset.make_loader(
                self.dataset_root or SAMPLES, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, size=int(s)),
            make_model=lambda n, m, t: TimmClassifier(
                model_name=m, num_classes=n, use_tta=(t != "off"), tta_level=t),
            make_metrics=lambda n, m: ClsMetrics(n) if HAVE_ALL and m == "all" else build_single_metric(m, n),
            resource_sampler=self.monitor.sample,
            stop_flag=self.stop_flag,
            reports_root=reports_root,
            configs=configs
        )
        worker.signals.progress.connect(self.progress.setValue)
        worker.signals.log.connect(lambda msg: self.results.append(msg))
        worker.signals.item_done.connect(lambda p: self.results.append(
            f"[SWEEP] {p['model']} | size={p['input_size']} | tta={p['tta_level']} | {p['metric']}={p['value']:.4f}"))
        worker.signals.done.connect(lambda i: self.results.append(
            f"\nSWEEP DONE: {i['done_items']}/{i['total_items']} configurations.\nSummary CSV: {i['csv']}"))
        self.pool.start(worker)


# =============================================================
# Entrypoint
# =============================================================
if __name__ == "__main__":
    import sys
    # Enforce offline behavior globally
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    app = QApplication(sys.argv)
    w = MainWindow()
    w.move(120, 120)
    w.show()
    sys.exit(app.exec())
