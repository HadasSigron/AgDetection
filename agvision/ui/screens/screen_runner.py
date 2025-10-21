from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Dict, Any, List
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

from core.db.client import DBClient
from core.registry.models import ModelRegistry
from core.config.schema import TaskType, Domain, ModelFormat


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
    """Return SHA256 of a file content. If file not accessible, return None."""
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
    Main runner screen.

    Notes:
    • Validates benchmark via state.benchmark_yaml (no dependency on selected_benchmark).
    • Registers the model in DB only when RUN is clicked.
    """

    image_process_requested = pyqtSignal(object)

    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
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

        self.cmb_view = QComboBox()
        self.cmb_view.addItems(["All runs of selected model", "Latest run per model"])
        self.cmb_view.currentIndexChanged.connect(self._on_view_changed)
        hb.addWidget(self.cmb_view)
        hb.addStretch(1)

        self.progress_panel = ProgressPanel()
        self.metrics_table = MetricsTable(self.state)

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
            QMessageBox.warning(self, "Missing benchmark", "Select and load a Benchmark before running.")
            return False
        return True

    def _maybe_update_model_signature(self) -> None:
        """Compute a stable signature for the selected model file and store on state."""
        path = getattr(self.state, "model_file", None)
        self.state.model_signature = _sha256_file(path) if path else None

    def _on_run(self) -> None:
        # Table layout
        self.metrics_table.refresh_metric_keys_from_state()
        self.metrics_table.set_task_type(self.state.taskType or "Detection")

        if not self._require_ready():
            return
        if self.worker is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        # Optional: signature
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
            "signature": getattr(self.state, "model_signature", None),
        }

        # Domain from selected tab
        dom_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
        dom = dom_map.get(self.state.domain, "plant_disease")

        # Device/batch overrides
        dev = (self.state.device or "Auto").strip().lower()
        dev = "auto" if dev == "auto" else ("cpu" if dev == "cpu" else "gpu")
        overrides: Dict[str, Any] = {
            "domain": dom,
            "eval": {
                "device": dev,
                "batch_size": int(self.state.batch_size or 2),
            }
        }

        # ---- Resolve task/domain without relying on selected_benchmark ----
        try:
            task_val = getattr(self.state, "taskType", None)
            if isinstance(task_val, str):
                task_val = TaskType(task_val.lower())
        except Exception:
            task_val = TaskType.detection

        try:
            domain_val = Domain(dom)
        except Exception:
            domain_val = Domain.plant_disease

        # ---- Register model NOW (only when user clicked RUN) ----
        weights_path = getattr(self.state, "model_file", None)
        fmt_str = getattr(self.state, "model_format", None)
        arch_name = getattr(self.state, "model_arch", None)
        if not weights_path or not fmt_str:
            QMessageBox.warning(self, "Missing model", "Model file or format is missing.")
            return

        try:
            db = DBClient()
            registry = ModelRegistry(db)
            fmt_enum = fmt_str if hasattr(fmt_str, "value") else ModelFormat(fmt_str)
            name_for_db = arch_name or Path(weights_path).stem

            model_id = registry.ensure_registered(
                name=name_for_db,
                format=fmt_enum,
                task=task_val,
                domain=domain_val,
                weights_path=Path(weights_path),
                extra_metadata={"source": "run_click", "arch": arch_name}
            )

            overrides.setdefault("model", {})
            overrides["model"]["id"] = model_id
            overrides.setdefault("task", getattr(task_val, "value", task_val))
            overrides.setdefault("domain", getattr(domain_val, "value", domain_val))
            # Ensure the exact benchmark UUID is passed to the worker
            if getattr(self.state, "benchmark_id", None):
                overrides.setdefault("benchmark", {})
                overrides["benchmark"]["id"] = str(self.state.benchmark_id)



            self.state.model_id = model_id
            self.state.run_overrides = overrides
            self.progress_panel.on_log(f"[UI] Model ensured in DB (id: {model_id})")
        except Exception as e:
            QMessageBox.critical(self, "DB error", f"Failed to register model in DB:\n{e}")
            return

        # ---- Start worker ----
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

        self.signals.result.connect(self._on_worker_result)
        self.signals.finished.connect(self._on_finished)

        QThreadPool.globalInstance().start(self.worker)

        self.run_controls.set_running(True)

        # Lock view to current benchmark
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
        self.metrics_table.set_filter_mode("current")

    def _on_stop(self) -> None:
        if self.worker is not None:
            self.cancel.set()
            self.progress_panel.on_log("\u23F9 Stop requested…")

    # ---------------- worker callbacks ----------------

    def _on_worker_result(self, payload: dict) -> None:
        """Append one row in the table when the worker returns a result."""
        try:
            task = str(payload.get("task", self.state.taskType or "Segmentation"))
            raw_metrics = dict(payload.get("metrics", {}) or {})
            artifacts = dict(payload.get("artifacts", {}) or {})

            self.metrics_table.set_task_type(task)
            metrics_for_table = _normalize_metrics_for_table(task, raw_metrics, artifacts)

            meta = {
                "model": self.state.model_file,
                "format": self.state.model_format or "?",
                "arch": self.state.model_arch or "?",
            }

            self.metrics_table.append_result(
                meta,
                metrics_for_table,
                getattr(self.state, "benchmark_id", None),
            )

            self._refresh_metrics_view()

        except Exception as e:
            self.progress_panel.on_log(f"[UI] Result handling error: {e}")

    def _on_finished(self, _result: Dict[str, Any]) -> None:
        self.run_controls.set_running(False)
        self.worker = None
        self.signals = None
        self.progress_panel.on_log("\u2705 Completed.")

    # ---------------- history view (DB) ----------------

    def _resolve_db_model_id(self) -> Optional[str]:
        """Try to resolve a model id from DB by path or by a display name on state."""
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
        """Reduce to the latest run per model_id using created_at."""
        latest: dict[str, Dict[str, Any]] = {}
        for r in rows:
            mid = str(r.get("model_id"))
            cur = latest.get(mid)
            if not cur or (r.get("created_at") and r["created_at"] > cur.get("created_at")):
                latest[mid] = r
        return sorted(latest.values(), key=lambda x: x.get("created_at"), reverse=True)

    def _refresh_metrics_view(self) -> None:
        """Refresh history table based on view combo and current benchmark id."""
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))

        b_id = getattr(self.state, "benchmark_id", None)
        if not b_id:
            return

        try:
            db = DBClient()
            view_idx = self.cmb_view.currentIndex()
            rows: List[Dict[str, Any]] = []

            if view_idx == 0:
                m_id = self._resolve_db_model_id()
                if not m_id:
                    self.metrics_table.replace_with_history([])
                    return
                rows = db.list_runs(model_id=m_id, benchmark_id=b_id, status=None, limit=None)
            else:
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

            # debug & graceful fallback
            shown_before = len(self.metrics_table._filtered_rows())
            self.progress_panel.on_log(
                f"[UI] history loaded: {len(normalized)} rows (current bench: {b_id}); "
                f"visible after filter: {shown_before}"
            )
            if shown_before == 0 and len(normalized) > 0:
                # If filtering by benchmark somehow hides rows, show all so the user sees something.
                self.metrics_table.set_filter_mode("all")
                self.progress_panel.on_log("[UI] no rows under current filter → switched 'Results' view to: all")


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
