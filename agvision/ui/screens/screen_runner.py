from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal, QThreadPool
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTabWidget, QSplitter, QMessageBox,
    QHBoxLayout, QPushButton, QComboBox
)

import threading
import os
import cv2

from agvision.ui.state.app_state import AppState
from agvision.ui.components.model_uploader import ModelUploader
from agvision.ui.components.benchmark_picker import BenchmarkPicker
from agvision.ui.components.run_controls import RunControls
from agvision.ui.components.progress_panel import ProgressPanel
from agvision.ui.components.metrics_table import MetricsTable
from agvision.ui.workers.api_worker import create_worker
from agvision.core.background.cancel_token import CancelToken
from agvision.ui.components.image_processing_dialog import ImageProcessingDialog
from agvision.ui.components.settings_panel import SettingsPanel
from agvision.ui.components.resources_panel import ResourcesPanel
from agvision.ui.workers.eval_worker import EvalWorker, WorkerSignals
from agvision.ui.workers.preproc_worker import PreprocWorker
from agvision.core.preprocessing.registry import get_algorithm
# Optional:
# from ui.components.resources_panel import ResourcesPane

from agvision.core.db.client import DBClient
from agvision.core.registry.models import ModelRegistry
from agvision.core.config.schema import TaskType, Domain, ModelFormat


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
    """Map runner metric keys -> the exact headers used by MetricsTable."""
    task = (task or "").lower()
    src = dict(metrics or {})
    out: dict[str, Any] = {}

    duration = src.get("duration")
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


def _seconds_between(started_at: Any, completed_at: Any) -> Optional[float]:
    """Compute runtime seconds from timestamp fields if available."""
    try:
        if not started_at or not completed_at:
            return None
        if isinstance(started_at, str):
            started_at = datetime.fromisoformat(started_at)
        if isinstance(completed_at, str):
            completed_at = datetime.fromisoformat(completed_at)
        return max(0.0, (completed_at - started_at).total_seconds())
    except Exception:
        return None


class RunnerScreen(QWidget):
    """
    Main runner screen.
    Notes:
    • Benchmarks are validated via state.benchmark_yaml.
    • Models are registered in DB when RUN is clicked.
    • History panel now reads JOBS (no RUNS).
    """

    image_process_requested = pyqtSignal(object)

    def __init__(self, state: AppState, parent: Optional[Widget] = None):
        super().__init__(parent)
        self.state = state
        self.cancel = CancelToken()
        self.worker: Optional[Any] = None  # Can be EvalWorker or APIEvalWorker
        self.signals: Optional[WorkerSignals] = None
        self._build()
        self._preproc_cancel_event: Optional[threading.Event] = None
        self._preproc_worker = None

    def _build(self) -> None:
        layout = QVBoxLayout(self)

        # Tabs per domain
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
        self.settings_btn = QPushButton("⚙️ Evaluation Settings", self)
        self.settings_btn.clicked.connect(self._on_open_settings)
        self.benchmark_picker = BenchmarkPicker(self.state)
        self.run_controls = RunControls(self.state)
        self.run_controls.run_requested.connect(self._on_run)
        self.run_controls.stop_requested.connect(self._on_stop)
        self.resources_panel = ResourcesPanel()

        left_l.addWidget(self.model_uploader)
        left_l.addWidget(self.image_proc_btn)
        left_l.addWidget(self.settings_btn)
        left_l.addWidget(self.benchmark_picker)
        left_l.addWidget(self.run_controls)
        left_l.addWidget(self.resources_panel)
        left_l.addStretch(1)

        # Right: log + view selector + table
        filter_bar = QWidget(); hb = QHBoxLayout(filter_bar)
        hb.setContentsMargins(0, 0, 0, 0)

        self.cmb_view = QComboBox()
        self.cmb_view.addItems(["All jobs of selected model", "Latest job per model"])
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
    
    def _on_open_settings(self) -> None:
        """Open evaluation settings dialog."""
        try:
            from PyQt6.QtWidgets import QDialog, QVBoxLayout, QDialogButtonBox
        except Exception:
            from PyQt5.QtWidgets import QDialog, QVBoxLayout, QDialogButtonBox
        
        # Create settings dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Evaluation Settings")
        dialog.setModal(True)
        dialog.resize(600, 400)
        
        layout = QVBoxLayout(dialog)
        
        # Add settings panel
        settings_panel = SettingsPanel()
        layout.addWidget(settings_panel)
        
        # Add dialog buttons
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)
        
        # Show dialog
        dialog.exec()

    def _process_image_hook(self, algorithm: object) -> None:
        self.state.image_processing_algorithm = algorithm if algorithm is not None else None
        self.state.image_processing_params = {}
        try:
            self.progress_panel.on_log(f"Image processing: {self.state.image_processing_algorithm or 'None'}")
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

    # ---------- NEW: ensure model registration in DB ----------
    def _ensure_model_registered(self) -> Optional[str]:
        """
        Ensure the current model is registered in DB and return model_id (or None on failure).
        Minimal and safe: does not change existing run logic; only registers if missing.
        """
        weights_path = getattr(self.state, "model_file", None)
        # Handle both enum and string for format
        fmt_raw = getattr(self.state, "model_format", None) or ""
        if hasattr(fmt_raw, "value"):
            fmt_str = str(fmt_raw.value).lower()
        else:
            fmt_str = str(fmt_raw).lower() if fmt_raw else ""
        arch_name = getattr(self.state, "model_arch", None) or (Path(weights_path).stem if weights_path else None)
        if not weights_path or not fmt_str:
            return None
        try:
            db = DBClient()
            reg = ModelRegistry(db)
            # Map enums defensively
            try:
                task_raw = self.state.taskType or "detection"
                if hasattr(task_raw, "value"):
                    task_str = task_raw.value
                else:
                    task_str = str(task_raw).lower()
                task_val = TaskType(task_str)
            except Exception:
                task_val = TaskType.detection
            try:
                dom_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
                domain_val = Domain(dom_map.get(self.state.domain, "plant_disease"))
            except Exception:
                domain_val = Domain.plant_disease
            fmt_enum = fmt_str if hasattr(fmt_str, "value") else ModelFormat(fmt_str)

            model_id = reg.ensure_registered(
                name=arch_name or Path(weights_path).stem,
                format=fmt_enum,
                task=task_val,
                domain=domain_val,
                weights_path=Path(weights_path),
                extra_metadata={"source": "ui.run_click"}
            )
            return model_id
        except Exception:
            return None

    def _start_eval_worker(self, dataset: Dict[str, Any], config: Dict[str, Any]):
        """
        Start the EvalWorker with a standard pattern:
          - create CancelToken for eval,
          - instantiate EvalWorker,
          - connect signals,
          - start the worker and flip UI-run state.
        """
        
        yaml_path = self.state.benchmark_yaml

        # Auto-model from AppState
        # Handle both enum (ModelFormat.onnx) and string ('onnx')
        fmt_raw = self.state.model_format or ""
        if hasattr(fmt_raw, "value"):
            # It's an enum, extract the value
            fmt = str(fmt_raw.value).strip().lower()
        else:
            # It's already a string
            fmt = str(fmt_raw).strip().lower()
        if fmt in (".onnx",):
            fmt = "onnx"
        auto_model = {
            "format": fmt or "onnx",
            "path": self.state.model_file,
            "imgsz": 640,
        }

        # Domain override from tabs
        dom_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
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

        # NEW: register model and inject model_id into overrides (so JOBS can be persisted)
        model_id = self._ensure_model_registered()
        if model_id:
            overrides.setdefault("model", {})
            overrides["model"]["id"] = model_id
            if getattr(self.state, "benchmark_id", None):
                overrides.setdefault("benchmark", {})
                overrides["benchmark"]["id"] = str(self.state.benchmark_id)
            try:
                self.progress_panel.on_log(f"[UI] Model ensured in DB (id: {model_id})")
            except Exception:
                pass
        else:
            try:
                self.progress_panel.on_log("[UI] Warning: model_id missing; job may not be saved to DB.")
            except Exception:
                pass

        self.cancel = CancelToken()
        
        # Use worker (tries API first, falls back to local automatically)
        self.progress_panel.on_log("Starting evaluation (API with local fallback)...")
        
        self.worker = create_worker(
            benchmark_yaml=str(yaml_path),
            auto_model=auto_model,
            overrides=overrides,
            cancel_token=self.cancel,
            force_local=self._is_local_mode_forced(),
            server_url=self._get_server_url()
        )
        self.signals = self.worker.signals
        self.signals.progress.connect(self.progress_panel.on_progress)
        self.signals.message.connect(self.progress_panel.on_log)
        self.signals.error.connect(self.progress_panel.on_log)
        self.signals.result.connect(self._on_worker_result)
        self.signals.finished.connect(self._on_finished)

        QThreadPool.globalInstance().start(self.worker)

        self.run_controls.set_running(True)
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
        # Removed stale checkbox reference; keep current benchmark filter
        self.metrics_table.set_filter_mode("current")

    def _on_run(self) -> None:
        # Table layout
        self.metrics_table.refresh_metric_keys_from_state()
        self.metrics_table.set_task_type(self.state.taskType or "Detection")

        if not self._require_ready():
            return
        if self.worker is not None or getattr(self, "_preproc_worker", None) is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        # Optional: signature
        self._maybe_update_model_signature()
        self.progress_panel.reset()

        # Build dataset/config placeholders
        base_dataset = {"benchmark_id": self.state.benchmark_id, "domain": self.state.domain}
        config = {
            "taskType": self.state.taskType,
            "device": self.state.device,
            "batch_size": self.state.batch_size,
            "metric_preset": self.state.metric_preset,
            # Image-processing hook (may be None)
            "image_processing": {
                "algorithm": self.state.image_processing_algorithm,
                "params": dict(self.state.image_processing_params or {}),
                # "outputs" will be filled after preproc finishes (if any)
            },
        }

        # If there is an image-processing algorithm selected, run preproc first
        if self.state.image_processing_algorithm:
            preproc_batch = self._build_preproc_batch_for_algorithm()
            if not preproc_batch:
                QMessageBox.warning(self, "No data", "No images available for preprocessing.")
                return

            self.run_controls.set_running(True)
            try:
                self.statusBar().showMessage("Running image preprocessing...")
            except Exception:
                pass

            self._preproc_cancel_event = threading.Event()

            # resolve alg instance from registry (if stored as name)
            try:
                alg = get_algorithm(self.state.image_processing_algorithm)
            except Exception:
                alg = self.state.image_processing_algorithm

            self._preproc_worker = PreprocWorker(
                alg=alg,
                batch=preproc_batch,
                config=config["image_processing"].get("params", {}),
                cancel_token=self._preproc_cancel_event,
                throttle_ms=50
            )
            self._preproc_worker.signals.progress.connect(self.progress_panel.on_progress)
            self._preproc_worker.signals.finished.connect(self._on_preproc_finished)
            self._preproc_worker.signals.error.connect(self._on_preproc_error)

            QThreadPool.globalInstance().start(self._preproc_worker)
            return

        # Otherwise — no preproc requested; start eval directly
        self._start_eval_worker(base_dataset, config)

    def _build_preproc_batch_for_algorithm(self):
        """
        Build the batch that the preproc algorithm expects.
        Currently: read selected images (paths) and return list of dicts with id,image,meta.
        You may change this to match your dataset source.
        """
        paths = getattr(self, "get_selected_image_paths", lambda: [])()
        if not paths:
            QMessageBox.warning(self, "No images", "No selected image paths available for preprocessing.")
            return []
        batch = []
        for i, p in enumerate(paths):
            img = cv2.imread(p)
            if img is None:
                continue
            batch.append({"id": os.path.basename(p), "image": img, "meta": {"src": p}})
        return batch

    def _on_preproc_progress(self, processed, total):
        # forward to panel (or custom handling)
        try:
            self.progress_panel.on_progress(processed, total)
        except Exception:
            pass

    def _on_preproc_error(self, tb_or_msg):
        # preproc failed — re-enable UI and report
        QMessageBox.critical(self, "Preprocessing error", str(tb_or_msg))
        self.run_controls.set_running(False)
        self._cleanup_preproc()

    def _on_preproc_finished(self, preproc_result: Dict[str, Any]):
        """
        Called when preproc finishes. Extract output paths (or save images) and then
        start EvalWorker with updated config.
        """
        items = preproc_result.get("items", []) or []
        output_paths = []
        for it in items:
            if it.get("output_path"):
                output_paths.append(it["output_path"])
                continue
            img = it.get("output_image")
            if img is not None:
                import tempfile, uuid
                out_dir = os.path.join(tempfile.gettempdir(), f"preproc_run_{uuid.uuid4().hex}")
                os.makedirs(out_dir, exist_ok=True)
                safe_id = "".join(c for c in it["id"] if c.isalnum() or c in ("_", "-"))[:64]
                out_path = os.path.join(out_dir, f"{safe_id}.png")
                cv2.imwrite(out_path, img)
                output_paths.append(out_path)

        base_dataset = {"benchmark_id": self.state.benchmark_id, "domain": self.state.domain}
        config = {
            "taskType": self.state.taskType,
            "device": self.state.device,
            "batch_size": self.state.batch_size,
            "metric_preset": self.state.metric_preset,
            "image_processing": {
                "algorithm": self.state.image_processing_algorithm,
                "params": dict(self.state.image_processing_params or {}),
                "outputs": output_paths,
            },
        }

        self._cleanup_preproc()
        self._start_eval_worker(base_dataset, config)

    def _cleanup_preproc(self):
        # disconnect signals if worker exists
        try:
            if getattr(self, "_preproc_worker", None):
                sigs = getattr(self._preproc_worker, "signals", None)
                if sigs:
                    try:
                        sigs.progress.disconnect(self.progress_panel.on_progress)
                    except Exception:
                        pass
                    try:
                        sigs.finished.disconnect(self._on_preproc_finished)
                    except Exception:
                        pass
                    try:
                        sigs.error.disconnect(self._on_preproc_error)
                    except Exception:
                        pass
        except Exception:
            pass

        # reset/cancel event and worker references
        self._preproc_cancel_event = None
        self._preproc_worker = None

    def _on_stop(self) -> None:
        # stop preproc if running
        if getattr(self, "_preproc_cancel_event", None):
            try:
                self._preproc_cancel_event.set()
                self.progress_panel.on_log("\u23F9 Preprocessing stop requested…")
            except Exception:
                pass

        # stop eval if running
        if self.worker is not None:
            self.cancel.set()
            self.progress_panel.on_log("\u23F9 Evaluation stop requested…")

    # ---------------- worker callbacks ----------------

    def _on_worker_result(self, payload: dict) -> None:
        try:
            self.progress_panel.on_log(f"[DEBUG] Received result payload: {list(payload.keys())}")
            task = str(payload.get("task", self.state.taskType or "Segmentation"))
            raw_metrics = dict(payload.get("metrics", {}) or {})
            artifacts = dict(payload.get("artifacts", {}) or {})
            self.progress_panel.on_log(f"[DEBUG] Metrics: {raw_metrics}")

            self.metrics_table.set_task_type(task)
            metrics_for_table = _normalize_metrics_for_table(task, raw_metrics, artifacts)

            # Handle enum vs string for format display
            fmt_display = self.state.model_format or "?"
            if hasattr(fmt_display, "value"):
                fmt_display = fmt_display.value
            
            meta = {
                "model": self.state.model_file,
                "format": fmt_display,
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

    # ---------------- API vs Local Mode Selection ----------------
    
    def _is_local_mode_forced(self) -> bool:
        """Check if local mode is explicitly forced."""
        import os
        env_setting = os.getenv("AGVISION_USE_API", "auto").lower()
        return env_setting in ("false", "0", "no", "local")
    
    def _get_server_url(self) -> str:
        """Get server URL from configuration."""
        import os
        return os.getenv("AGVISION_SERVER_URL", "http://localhost:8000")
    
    # ---------------- external API ----------------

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
        """Reduce to the latest job per model_id using created_at."""
        latest: dict[str, Dict[str, Any]] = {}
        for r in rows:
            mid = str(r.get("model_id"))
            cur = latest.get(mid)
            if not cur or (r.get("created_at") and r["created_at"] > cur.get("created_at")):
                latest[mid] = r
        return sorted(latest.values(), key=lambda x: x.get("created_at"), reverse=True)

    def _refresh_metrics_view(self) -> None:
        """Refresh history table based on view combo and current benchmark id (JOBS)."""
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
                rows = db.list_jobs(model_id=m_id, benchmark_id=b_id, status=None, limit=None)
            else:
                rows = db.list_latest_job_per_model_for_benchmark(benchmark_id=b_id)

            normalized = []
            for r in rows:
                # Compute 'duration' from timestamps if possible
                dur = _seconds_between(r.get("started_at"), r.get("completed_at"))
                meta = {
                    "model": r.get("model_id", "?"),
                    "format": "-",
                    "arch": "-",
                    "duration": dur if dur is not None else "-",
                }
                metrics = r.get("metrics", {}) or {}
                normalized.append({"meta": meta, "metrics": metrics, "benchmark": str(b_id)})

            self.metrics_table.replace_with_history(normalized)

            shown_before = len(self.metrics_table._filtered_rows())
            self.progress_panel.on_log(
                f"[UI] history (jobs) loaded: {len(normalized)} rows (bench: {b_id}); visible: {shown_before}"
            )
            if shown_before == 0 and len(normalized) > 0:
                self.metrics_table.set_filter_mode("all")
                self.progress_panel.on_log("[UI] no rows under current filter → switched 'Results' view to: all")

        except Exception as e:
            try:
                self.progress_panel.on_log(f"[UI] history load error: {e}")
            except Exception:
                pass
