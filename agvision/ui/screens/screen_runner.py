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

# UI talks only with RunnerAPI (no DB client in UI)
from agvision.core.runners.api import RunnerAPI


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
    UI remains thin: all DB flows via RunnerAPI / business layer.
    """

    image_process_requested = pyqtSignal(object)

    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        if not hasattr(self.state, "runner") or self.state.runner is None:
            self.state.runner = RunnerAPI()  # inject shared service once

        self.cancel = CancelToken()
        self.worker: Optional[Any] = None  # EvalWorker or API worker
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

    @pyqtSlot(int)
    def _on_domain_change(self, idx: int) -> None:
        self.state.domain = ["P1", "P2", "P3", "P4"][idx]
        self.benchmark_picker.on_domain_changed()
        self.metrics_table.set_current_benchmark(None)
        self._refresh_metrics_view()

    def _on_view_changed(self, _idx: int) -> None:
        self._refresh_metrics_view()

    def _on_open_image_processing(self) -> None:
        dlg = ImageProcessingDialog(parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            algo = dlg.selected_algorithm()
            self.image_process_requested.emit(algo)

    def _on_open_settings(self) -> None:
        try:
            from PyQt6.QtWidgets import QDialog, QVBoxLayout, QDialogButtonBox
        except Exception:
            from PyQt5.QtWidgets import QDialog, QVBoxLayout, QDialogButtonBox

        dialog = QDialog(self)
        dialog.setWindowTitle("Evaluation Settings")
        dialog.setModal(True)
        dialog.resize(600, 400)
        layout = QVBoxLayout(dialog)
        settings_panel = SettingsPanel()
        layout.addWidget(settings_panel)
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)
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
        path = getattr(self.state, "model_file", None)
        self.state.model_signature = _sha256_file(path) if path else None

    def _start_eval_worker(self):
        """Start evaluation worker that delegates orchestration to business layer."""
        yaml_path = self.state.benchmark_yaml
        auto_model = {
            "format": (self.state.model_format or "").strip().lower() or "onnx",
            "path": self.state.model_file,
            "imgsz": 640,
        }

        dom_map = {"P1": "weeds", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
        dom = dom_map.get(self.state.domain, "plant_disease")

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
        self.progress_panel.on_log("Starting evaluation (business-layer orchestration)...")

        self.worker = EvalWorker(
            benchmark_yaml=str(yaml_path),
            auto_model=auto_model,
            model_name=None,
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
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
        self.metrics_table.set_filter_mode("current")

    def _on_run(self) -> None:
        self.metrics_table.refresh_metric_keys_from_state()
        self.metrics_table.set_task_type(self.state.taskType or "Detection")

        if not self._require_ready():
            return
        if self.worker is not None or getattr(self, "_preproc_worker", None) is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        self._maybe_update_model_signature()
        self.progress_panel.reset()

        if self.state.image_processing_algorithm:
            preproc_batch = self._build_preproc_batch_for_algorithm()
            if not preproc_batch:
                QMessageBox.warning(self, "No data", "No images available for preprocessing.")
                return
            self._run_preproc_then_eval(preproc_batch)
            return

        self._start_eval_worker()

    def _run_preproc_then_eval(self, preproc_batch: List[Dict[str, Any]]):
        self.run_controls.set_running(True)
        try:
            self.statusBar().showMessage("Running image preprocessing...")
        except Exception:
            pass

        self._preproc_cancel_event = threading.Event()
        try:
            alg = get_algorithm(self.state.image_processing_algorithm)
        except Exception:
            alg = self.state.image_processing_algorithm

        self._preproc_worker = PreprocWorker(
            alg=alg,
            batch=preproc_batch,
            config=dict(self.state.image_processing_params or {}),
            cancel_token=self._preproc_cancel_event,
            throttle_ms=50
        )
        self._preproc_worker.signals.progress.connect(self.progress_panel.on_progress)
        self._preproc_worker.signals.finished.connect(self._on_preproc_finished)
        self._preproc_worker.signals.error.connect(self._on_preproc_error)

        QThreadPool.globalInstance().start(self._preproc_worker)

    def _build_preproc_batch_for_algorithm(self):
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

    def _on_preproc_error(self, tb_or_msg):
        QMessageBox.critical(self, "Preprocessing error", str(tb_or_msg))
        self.run_controls.set_running(False)
        self._cleanup_preproc()

    def _on_preproc_finished(self, preproc_result: Dict[str, Any]):
        self._cleanup_preproc()
        self._start_eval_worker()

    def _cleanup_preproc(self):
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

        self._preproc_cancel_event = None
        self._preproc_worker = None

    def _on_stop(self) -> None:
        if getattr(self, "_preproc_cancel_event", None):
            try:
                self._preproc_cancel_event.set()
                self.progress_panel.on_log("\u23F9 Preprocessing stop requested…")
            except Exception:
                pass
        if self.worker is not None:
            self.cancel.set()
            self.progress_panel.on_log("\u23F9 Evaluation stop requested…")

    def _on_worker_result(self, payload: Dict[str, Any]) -> None:
        try:
            task = payload.get("task") or getattr(self.state, "taskType", "segmentation")
            metrics = payload.get("metrics") or {}
            artifacts = payload.get("artifacts") or {}

            self.metrics_table.set_task_type(task)
            metrics_for_table = _normalize_metrics_for_table(task, metrics, artifacts)

            # Prefer meta from gateway (includes model label/format/arch/duration)
            meta = dict(payload.get("meta") or {})

            # Legacy fallback if meta missing
            if not meta:
                meta = {
                    "model": getattr(self.state, "model_name", None)
                             or getattr(self.state, "model_file", None)
                             or "?",
                    "format": getattr(self.state, "model_format", None) or "?",
                    "arch": getattr(self.state, "model_arch", None) or "?",
                }

            self.metrics_table.append_result(meta, metrics_for_table,
                                             getattr(self.state, "benchmark_id", None))
            self._refresh_metrics_view()

        except Exception as e:
            self.progress_panel.on_log(f"[UI] Result handling error: {e}")

            self.progress_panel.on_log(f"[UI] Result handling error: {e}")

    def _on_finished(self, _result: Dict[str, Any]) -> None:
        self.run_controls.set_running(False)
        self.worker = None
        self.signals = None
        self.progress_panel.on_log("\u2705 Completed.")

    def _is_local_mode_forced(self) -> bool:
        """Check if local mode is explicitly forced."""
        import os
        env_setting = os.getenv("AGVISION_USE_API", "auto").lower()
        return env_setting in ("false", "0", "no", "local")

    def _get_server_url(self) -> str:
        """Get server URL from configuration."""
        import os
        return os.getenv("AGVISION_SERVER_URL", "http://localhost:8000")


    def _resolve_db_model_id(self) -> Optional[str]:
        try:
            runner: RunnerAPI = self.state.runner  # type: ignore
            if getattr(self.state, "model_file", None):
                mid = runner.get_model_id_by_path(self.state.model_file)
                if mid:
                    return mid
            if getattr(self.state, "model_name", None):
                mid = runner.get_model_id_by_name(self.state.model_name)
                if mid:
                    return mid
        except Exception:
            pass
        return None

    def _latest_per_model(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        latest: dict[str, Dict[str, Any]] = {}
        for r in rows:
            mid = str(r.get("model_id"))
            cur = latest.get(mid)
            if not cur or (r.get("created_at") and r["created_at"] > cur.get("created_at")):
                latest[mid] = r
        return sorted(latest.values(), key=lambda x: x.get("created_at"), reverse=True)

    from datetime import datetime
    from typing import Any, Dict, List

    

    def _refresh_metrics_view(self) -> None:
        """Reload jobs history into the metrics table according to the current view mode."""
        benchmark_id = getattr(self.state, "benchmark_id", None)
        self.metrics_table.set_current_benchmark(benchmark_id)

        if not benchmark_id:
            return

        try:
            # RunnerAPI is attached to the state (do not use self.runner directly)
            runner: RunnerAPI = self.state.runner  # type: ignore

            view_idx = self.cmb_view.currentIndex()
            rows: List[Dict[str, Any]]

            if view_idx == 0:
                # "All jobs of selected model" (fallback: all jobs of the benchmark)
                model_id = self._resolve_db_model_id()
                if model_id:
                    rows = runner.list_jobs(model_id=model_id, benchmark_id=benchmark_id)
                else:
                    rows = runner.list_jobs(benchmark_id=benchmark_id)
            else:
                # "Latest job per model"
                rows = runner.list_latest_job_per_model_for_benchmark(benchmark_id)

            normalized: List[Dict[str, Any]] = []

            for r in rows:
                duration = _seconds_between(r.get("started_at"), r.get("completed_at"))

                meta = {
                    "date": _format_job_time(
                        r.get("completed_at") or r.get("started_at") or r.get("created_at")
                    ),
                    "model": (
                        r.get("model_name")
                        or r.get("model_label")
                        or r.get("model")
                        or r.get("model_path")
                        or r.get("model_id", "?")
                    ),
                    "format": r.get("model_format") or r.get("format") or "?",
                    "arch": r.get("model_arch") or r.get("arch") or "?",
                    "duration": duration if duration is not None else "-",
                }

                metrics = r.get("metrics", {}) or {}
                normalized.append(
                    {"meta": meta, "metrics": metrics, "benchmark": str(benchmark_id)}
                )

            self.metrics_table.replace_with_history(normalized)

            try:
                # Re-apply header state (ensures default Combined Score DESC if first time)
                self.metrics_table._restore_sort_state_or_default()
            except Exception:
                pass

            visible_rows = len(self.metrics_table._filtered_rows())
            self.progress_panel.on_log(
                f"[UI] history (jobs) loaded: {len(normalized)} rows (bench: {benchmark_id}); visible: {visible_rows}"
            )
            if visible_rows == 0 and len(normalized) > 0:
                self.metrics_table.set_filter_mode("all")
                self.progress_panel.on_log(
                    "[UI] no rows under current filter → switched 'Results' view to: all"
                )

        except Exception as e:
            try:
                self.progress_panel.on_log(f"[UI] history load error: {e}")
            except Exception:
                pass

def _format_job_time(val: Any) -> str:
        """Format job timestamp value into a human-readable string."""
        if not val:
            return "-"
        try:
            if isinstance(val, str):
                return datetime.fromisoformat(val).strftime("%Y-%m-%d %H:%M:%S")
            if hasattr(val, "strftime"):
                return val.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
        return str(val)
