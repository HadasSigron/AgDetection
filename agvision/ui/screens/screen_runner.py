from __future__ import annotations

import hashlib
from typing import Optional, Dict, Any, Tuple, List
from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal, QThreadPool
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTabWidget, QSplitter, QMessageBox,
    QHBoxLayout, QPushButton, QComboBox
)

from ui.state.app_state import AppState
from ui.components.model_uploader import ModelUploader
from ui.components.benchmark_picker import BenchmarkPicker
from ui.components.run_controls import RunControls
from ui.components.progress_panel import ProgressPanel
from ui.components.metrics_table import MetricsTable
from ui.workers.eval_worker import EvalWorker, WorkerSignals
from core.background.cancel_token import CancelToken
from ui.components.image_processing_dialog import ImageProcessingDialog

from core.db.client import DBClient  # used for fetching history


# ---------------- metric name mapping ----------------

def _segmentation_aliases() -> dict[str, str]:
    return {
        "miou": "mIoU",
        "mean_iou": "mIoU",
        "pixel_accuracy": "Pixel Accuracy",
        "pa": "Pixel Accuracy",
        "dice": "Dice/F1",
        "dice_f1": "Dice/F1",
        "f1": "Dice/F1",
        "precision": "Precision",
        "recall": "Recall",
    }


def _normalize_metrics_for_table(task: str, metrics: dict, artifacts: dict) -> dict[str, Any]:
    """
    Map runner metric keys -> the exact headers used by MetricsTable.
    Keep 'duration' inside metrics for the table's 'Run time' column.
    """
    task = (task or "").lower()
    src = dict(metrics or {})
    out: dict[str, Any] = {}

    # Prefer duration from metrics; if missing, take runtime from artifacts
    duration = src.get("duration")
    if duration is None:
        rt = artifacts.get("runtime_sec")
        if rt is not None:
            duration = str(rt)

    if task == "segmentation":
        alias = _segmentation_aliases()
        for k, v in src.items():
            if k == "duration":
                continue
            dk = alias.get(str(k).lower())
            if dk is None:
                dk = k if any(c.isupper() for c in str(k)) else str(k).replace("_", " ").title()
            out[dk] = v
    else:
        out.update(src)

    if duration is not None:
        out["duration"] = duration
    return out


# ---------------- utilities (model change detection) ----------------

def _sha256_file(path: str, chunk: int = 1024 * 1024) -> Optional[str]:
    """
    Return SHA256 of a file content. If file not accessible, return None.
    """
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except Exception:
        return None


# ---------------- main screen ----------------

class RunnerScreen(QWidget):
    """
    Main runner screen: left inputs, right outputs.

    Notes:
    • Preserves the original run flow and table updates.
    • Locks table filtering to the current benchmark (checkbox removed).
    • Adds model-change detection hook via SHA256 of the uploaded model file.
      The hash is placed on state (state.model_signature) so downstream save logic
      can decide to skip saving when model didn't change.
    """

    image_process_requested = pyqtSignal(object)

    def __init__(self, state: AppState, parent: Optional[Widget] = None):
        super().__init__(parent)
        self.state = state
        self.cancel = CancelToken()
        self.worker: Optional[EvalWorker] = None
        self.signals: Optional[WorkerSignals] = None
        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)

        # Tabs for different domains
        self.tabs = QTabWidget()
        domain_names = {
            "P1": "Weed",
            "P2": "Plant Disease",
            "P3": "Fruit",
            "P4": "Low-altitude Drone Imagery"
        }
        for code, name in domain_names.items():
            tab = QWidget()
            self.tabs.addTab(tab, f"{code} — {name}")
        self.tabs.currentChanged.connect(self._on_domain_change)
        layout.addWidget(self.tabs)

        # Split: left inputs, right outputs
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget(); left_l = QVBoxLayout(left)
        right = QWidget(); right_l = QVBoxLayout(right)

        # Left controls
        self.model_uploader = ModelUploader(self.state)
        self.image_proc_btn = QPushButton("Image Processing", self)
        self.image_proc_btn.clicked.connect(self._on_open_image_processing)
        self.benchmark_picker = BenchmarkPicker(self.state)
        self.run_controls = RunControls(self.state)
        self.run_controls.run_requested.connect(self._on_run)
        self.run_controls.stop_requested.connect(self._on_stop)

        left_l.addWidget(self.model_uploader)
        left_l.addWidget(self.image_proc_btn)
        left_l.addWidget(self.benchmark_picker)
        left_l.addWidget(self.run_controls)
        left_l.addStretch(1)

        # Right: log + view selector + table
        filter_bar = QWidget(); hb = QHBoxLayout(filter_bar)
        hb.setContentsMargins(0, 0, 0, 0)

        # View mode combo (unchanged)
        self.cmb_view = QComboBox()
        self.cmb_view.addItems([
            "All runs of selected model",
            "Latest run per model",
        ])
        self.cmb_view.currentIndexChanged.connect(self._on_view_changed)
        hb.addWidget(self.cmb_view)
        hb.addStretch(1)

        self.progress_panel = ProgressPanel()
        self.metrics_table = MetricsTable(self.state)

        # Always filter by the current benchmark
        self.metrics_table.set_filter_mode("current")
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))

        right_l.addWidget(self.progress_panel)
        right_l.addWidget(filter_bar)
        right_l.addWidget(self.metrics_table)

        split.addWidget(left); split.addWidget(right)
        split.setStretchFactor(0, 0); split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)

        self.image_process_requested.connect(self._process_image_hook)

    # ---------------- domain/view ----------------

    @pyqtSlot(int)
    def _on_domain_change(self, idx: int) -> None:
        self.state.domain = ["P1", "P2", "P3", "P4"][idx]
        self.benchmark_picker.on_domain_changed()
        self.metrics_table.set_current_benchmark(None)
        self._refresh_metrics_view()

    def _on_view_changed(self, _idx: int) -> None:
        self._refresh_metrics_view()

    # ---------------- image processing ----------------

    def _on_open_image_processing(self) -> None:
        dlg = ImageProcessingDialog(parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            algo = dlg.selected_algorithm()
            self.image_process_requested.emit(algo)

    def _process_image_hook(self, algorithm: object) -> None:
        self.state.image_processing_algorithm = algorithm if algorithm is not None else None
        self.state.image_processing_params = {}
        try:
            self.progress_panel.on_log(
                f"Image processing: {self.state.image_processing_algorithm or 'None'}"
            )
        except Exception:
            pass

    # ---------------- run lifecycle ----------------

    def _require_ready(self) -> bool:
        if not self.state.model_file:
            QMessageBox.warning(self, "Error", "Please upload a model first.")
            return False
        if not self.state.benchmark_yaml:
            QMessageBox.warning(self, "Error", "Please enter and load a Benchmark ID (YAML).")
            return False
        return True

    def _maybe_update_model_signature(self) -> None:
        """
        Compute a stable signature for the currently selected model file and place it on state.
        Downstream persistence can use state.model_signature to decide whether to save a run
        or skip (if identical to last signature in DB).
        """
        path = getattr(self.state, "model_file", None)
        self.state.model_signature = _sha256_file(path) if path else None

    def _on_run(self) -> None:
        # Table layout remains as before
        self.metrics_table.refresh_metric_keys_from_state()
        self.metrics_table.set_task_type(self.state.taskType or "Detection")

        if not self._require_ready():
            return
        if self.worker is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        # Compute signature (used by persistence layer to detect model changes)
        self._maybe_update_model_signature()

        self.progress_panel.reset()

        yaml_path = self.state.benchmark_yaml

        # Auto-model from AppState
        fmt = (self.state.model_format or "").strip().lower()
        if fmt in (".onnx",):
            fmt = "onnx"
        auto_model = {
            "format": fmt or "onnx",
            "path": self.state.model_file,
            "imgsz": 640,
            # Optional: expose signature to worker (if it saves to DB)
            "signature": getattr(self.state, "model_signature", None),
        }

        # Domain override from tabs
        dom_map = {"P1": "weeds", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
        dom = dom_map.get(self.state.domain, "plant_disease")

        # Device/batch overrides + domain
        dev = (self.state.device or "Auto").strip().lower()
        dev = "auto" if dev == "auto" else ("cpu" if dev == "cpu" else "gpu")
        overrides = {
            "domain": dom,
            "eval": {
                "device": dev,
                "batch_size": int(self.state.batch_size or 2),
            }
        }

        self.cancel = CancelToken()
        self.worker = EvalWorker(
            benchmark_yaml=str(yaml_path),
            auto_model=auto_model,
            overrides=overrides,
            cancel_token=self.cancel,
        )
        self.signals = self.worker.signals
        self.signals.progress.connect(self.progress_panel.on_progress)
        self.signals.message.connect(self.progress_panel.on_log)
        self.signals.error.connect(self.progress_panel.on_log)

        # Append one row per run on 'result' (unchanged behavior)
        self.signals.result.connect(self._on_worker_result)
        self.signals.finished.connect(self._on_finished)

        QThreadPool.globalInstance().start(self.worker)

        self.run_controls.set_running(True)

        # Always lock view to current benchmark
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
        self.metrics_table.set_filter_mode("current")

    def _on_stop(self) -> None:
        if self.worker is not None:
            self.cancel.set()
            self.progress_panel.on_log("\u23F9 Stop requested…")

    # ---------------- worker callbacks ----------------

    def _on_worker_result(self, payload: dict) -> None:
        """
        Called when EvalWorker emits the result payload:
          - switch table to correct task
          - normalize metric keys to table headers
          - append exactly one row
        """
        try:
            task = str(payload.get("task", self.state.taskType or "Segmentation"))
            raw_metrics = dict(payload.get("metrics", {}) or {})
            artifacts = dict(payload.get("artifacts", {}) or {})

            # Choose table layout by task (affects header columns)
            self.metrics_table.set_task_type(task)

            # Map metric keys and keep 'duration'
            metrics_for_table = _normalize_metrics_for_table(task, raw_metrics, artifacts)

            # Meta columns
            meta = {
                "model": self.state.model_file,
                "format": self.state.model_format or "?",
                "arch": self.state.model_arch or "?",
            }

            # Append UI row (unchanged)
            self.metrics_table.append_result(
                meta,
                metrics_for_table,
                getattr(self.state, "benchmark_id", None),
            )

            # After new result arrived, refresh history view if needed
            self._refresh_metrics_view()

        except Exception as e:
            self.progress_panel.on_log(f"[UI] Result handling error: {e}")

    def _on_finished(self, _result: Dict[str, Any]) -> None:
        """
        End-of-run cleanup. We do NOT append rows here (already handled in _on_worker_result).
        """
        self.run_controls.set_running(False)
        self.worker = None
        self.signals = None
        self.progress_panel.on_log("\u2705 Completed.")

    # ---------------- history view (DB) ----------------

    def _resolve_db_model_id(self) -> Optional[str]:
        """
        Try to resolve a model id from DB by 'path' first and optionally by a display name on state.
        This does not change the DB — just attempts to map the current selection to a model row.
        """
        try:
            db = DBClient()
            if getattr(self.state, "model_file", None):
                row = getattr(db, "get_model_by_path", None)
                m = db.get_model_by_path(self.state.model_file) if callable(row) else None
                if m and m.get("id"):
                    return m["id"]
            if getattr(self.state, "model_name", None):
                row = getattr(db, "get_model_by_name", None)
                m = db.get_model_by_name(self.state.model_name) if callable(row) else None
                if m and m.get("id"):
                    return m["id"]
        except Exception:
            pass
        return None

    def _latest_per_model(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Reduce a list of run rows to the latest run per model_id, using created_at.
        This is done on the UI side so we don't depend on a new DB method.
        """
        latest: dict[str, Dict[str, Any]] = {}
        for r in rows:
            mid = str(r.get("model_id"))
            cur = latest.get(mid)
            if not cur or (r.get("created_at") and r["created_at"] > cur.get("created_at")):
                latest[mid] = r
        return sorted(latest.values(), key=lambda x: x.get("created_at"), reverse=True)

    def _refresh_metrics_view(self) -> None:
        """
        Load history rows from DB based on:
         • view combo (all runs of selected model vs latest per model)
         • current benchmark id
        Then replace the right table content with the normalized rows.
        Always filtered to the current benchmark.
        """
        # Always keep table bound to the current benchmark
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))

        b_id = getattr(self.state, "benchmark_id", None)
        if not b_id:
            return

        try:
            db = DBClient()
            view_idx = self.cmb_view.currentIndex()
            rows: List[Dict[str, Any]] = []

            if view_idx == 0:
                # All runs of the selected model on current benchmark
                m_id = self._resolve_db_model_id()
                if not m_id:
                    self.metrics_table.replace_with_history([])
                    return
                rows = db.list_runs(model_id=m_id, benchmark_id=b_id, status=None, limit=None)
            else:
                # Latest run per model on current benchmark
                rows = db.list_runs(benchmark_id=b_id, status=None, limit=None)
                rows = self._latest_per_model(rows)

            normalized = []
            for r in rows:
                meta = {
                    "model": r.get("model_id", "?"),
                    "format": "-",
                    "arch": "-",
                    "duration": r.get("runtime_sec"),
                }
                metrics = r.get("metrics", {}) or {}
                normalized.append({"meta": meta, "metrics": metrics, "benchmark": str(b_id)})

            self.metrics_table.replace_with_history(normalized)

        except Exception as e:
            try:
                self.progress_panel.on_log(f"[UI] history load error: {e}")
            except Exception:
                pass

    # ---------------- external API ----------------

    def on_task_changed(self) -> None:
        """Call this after TaskSelectScreen sets state.taskType."""
        try:
            self.metrics_table.set_task_type(self.state.taskType or "Detection")
        except Exception:
            pass
