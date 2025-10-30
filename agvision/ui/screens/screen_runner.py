from __future__ import annotations
from typing import Optional, Dict, Any
import threading
import os
import cv2
from pathlib import Path
from ui.components.run_download_link import RunDownloadLink

# Qt (PyQt6 preferred)
from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal, QThreadPool
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTabWidget, QSplitter, QMessageBox,
    QCheckBox, QHBoxLayout, QPushButton
)

from agvision.ui.state.app_state import AppState
from agvision.ui.components.model_uploader import ModelUploader
from agvision.ui.components.benchmark_picker import BenchmarkPicker
from agvision.ui.components.run_controls import RunControls
from agvision.ui.components.progress_panel import ProgressPanel
from agvision.ui.components.metrics_table import MetricsTable
from agvision.ui.components.resources_panel import ResourcesPanel
from agvision.ui.components.image_processing_dialog import ImageProcessingDialog

from agvision.ui.workers.eval_worker import EvalWorker, WorkerSignals
from agvision.ui.workers.preproc_worker import PreprocWorker
from agvision.core.preprocessing.registry import get_algorithm
from agvision.core.background.cancel_token import CancelToken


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


# ---------------- main screen ----------------

class RunnerScreen(QWidget):
    """
    Main runner screen: left inputs, right outputs.
    """

    image_process_requested = pyqtSignal(object)

    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        self.cancel = CancelToken()
        self.worker: Optional[EvalWorker] = None
        self.signals: Optional[WorkerSignals] = None
        self.thread_pool = QThreadPool.globalInstance()  # QRunnable executor

        self._preproc_cancel_event: Optional[threading.Event] = None
        self._preproc_worker: Optional[PreprocWorker] = None

        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)

        # Tabs P1..P4 (domain)
        self.tabs = QTabWidget()
        for name in ("P1", "P2", "P3", "P4"):
            self.tabs.addTab(QWidget(), name)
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
        self.resources_panel = ResourcesPanel()

        left_l.addWidget(self.model_uploader)
        left_l.addWidget(self.image_proc_btn)
        left_l.addWidget(self.benchmark_picker)
        left_l.addWidget(self.run_controls)
        left_l.addWidget(self.resources_panel)
        left_l.addStretch(1)

        # Right: log + filter + table
        filter_bar = QWidget(); hb = QHBoxLayout(filter_bar)
        hb.setContentsMargins(0, 0, 0, 0)
        self.chk_show_current_only = QCheckBox("Show only current benchmark")
        self.chk_show_current_only.setChecked(True)
        self.chk_show_current_only.stateChanged.connect(self._on_filter_toggle)
        hb.addWidget(self.chk_show_current_only); hb.addStretch(1)
        self.download_link = RunDownloadLink(self)
        self.download_link.setVisible(False)
        right_l.addWidget(self.download_link)
        self.progress_panel = ProgressPanel()
        self.metrics_table = MetricsTable(self.state)
        
        right_l.addWidget(self.progress_panel)
        right_l.addWidget(filter_bar)
        right_l.addWidget(self.metrics_table)

        split.addWidget(left); split.addWidget(right)
        split.setStretchFactor(0, 0); split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)

        # Initialize table filter
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
        self.image_process_requested.connect(self._process_image_hook)

    # ---------------- domain/filter ----------------

    @pyqtSlot(int)
    def _on_domain_change(self, idx: int) -> None:
        self.state.domain = ["P1", "P2", "P3", "P4"][idx]
        self.benchmark_picker.on_domain_changed()
        self.metrics_table.set_current_benchmark(None)

    def _on_filter_toggle(self, _state: int) -> None:
        mode = "current" if self.chk_show_current_only.isChecked() else "all"
        self.metrics_table.set_filter_mode(mode)
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))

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

    def _build_eval_params(self, image_outputs: Optional[list[str]] = None) -> tuple[dict, dict]:
        """
        Build (auto_model, overrides) for EvalWorker in YAML mode, based on AppState.
        """
        # Auto-model from AppState
        fmt = (self.state.model_format or "").strip().lower()
        if fmt in (".onnx",):
            fmt = "onnx"
        auto_model = {
            "format": fmt or "onnx",
            "path": self.state.model_file,
            "imgsz": int(getattr(self.state, "imgsz", 640) or 640),
        }

        # Domain override from tabs
        dom_map = {"P1": "weeds", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
        dom = dom_map.get(self.state.domain, "plant_disease")

        # Device/batch overrides + domain
        dev = (self.state.device or "Auto").strip().lower()
        dev = "auto" if dev == "auto" else ("cpu" if dev == "cpu" else "gpu")

        overrides: Dict[str, Any] = {
            "domain": dom,
            "eval": {
                "device": dev,
                "batch_size": int(self.state.batch_size or 2),
            }
        }
        if image_outputs:
            overrides["image_processing"] = {"outputs": list(image_outputs)}

        return auto_model, overrides

    def _start_eval_worker(self, image_outputs: Optional[list[str]] = None) -> None:
        """
        Start the EvalWorker in YAML mode:
          - build auto_model + overrides
          - instantiate EvalWorker with benchmark_yaml
          - connect signals
          - submit to QThreadPool
        """
        self.cancel = CancelToken()

        auto_model, overrides = self._build_eval_params(image_outputs=image_outputs)
        self.worker = EvalWorker(
            benchmark_yaml=str(self.state.benchmark_yaml),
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

        # QRunnable starts via QThreadPool (never call .start() on QRunnable)
        self.thread_pool.start(self.worker)

        self.run_controls.set_running(True)
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
        self.metrics_table.set_filter_mode(
            "current" if self.chk_show_current_only.isChecked() else "all"
        )

        try:
            # Optional status area (only if your window has it)
            self.statusBar().showMessage("Running evaluation…")
        except Exception:
            pass

    def _on_run(self) -> None:
        # Default table layout until the worker returns the real task
        self.metrics_table.refresh_metric_keys_from_state()
        self.metrics_table.set_task_type(self.state.taskType or "Detection")

        if not self._require_ready():
            return
        if self.worker is not None or getattr(self, "_preproc_worker", None) is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        self.progress_panel.reset()

        # If an image-processing algorithm is selected, run preproc first
        if self.state.image_processing_algorithm:
            preproc_batch = self._build_preproc_batch_for_algorithm()
            if not preproc_batch:
                QMessageBox.warning(self, "No data", "No images available for preprocessing.")
                return

            self.run_controls.set_running(True)
            try:
                self.statusBar().showMessage("Running image preprocessing…")
            except Exception:
                pass

            self._preproc_cancel_event = threading.Event()

            # resolve algorithm instance
            try:
                alg = get_algorithm(self.state.image_processing_algorithm)
            except Exception:
                alg = self.state.image_processing_algorithm  # already an instance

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

            self.thread_pool.start(self._preproc_worker)
            return

        # Otherwise: start eval directly
        self._start_eval_worker(image_outputs=None)

    def _build_preproc_batch_for_algorithm(self):
        """
        Build the batch that the preproc algorithm expects.
        Currently: read selected images (paths) and return list of dicts with id,image,meta.
        Adjust to match your dataset source if needed.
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

    def _on_preproc_error(self, tb_or_msg):
        QMessageBox.critical(self, "Preprocessing error", str(tb_or_msg))
        self.run_controls.set_running(False)
        self._cleanup_preproc()

    def _on_preproc_finished(self, preproc_result: Dict[str, Any]):
        """
        Called when preproc finishes.
        Extract output paths (or save images) and start EvalWorker with these outputs.
        """
        items = preproc_result.get("items", []) or []
        output_paths: list[str] = []
        for it in items:
            if it.get("output_path"):
                output_paths.append(it["output_path"])
                continue
            img = it.get("output_image")
            if img is not None:
                import tempfile, uuid
                out_dir = os.path.join(tempfile.gettempdir(), f"preproc_run_{uuid.uuid4().hex}")
                os.makedirs(out_dir, exist_ok=True)
                safe_id = "".join(c for c in it.get("id", "img") if c.isalnum() or c in ("_", "-"))[:64]
                out_path = os.path.join(out_dir, f"{safe_id}.png")
                cv2.imwrite(out_path, img)
                output_paths.append(out_path)

        self._cleanup_preproc()
        self._start_eval_worker(image_outputs=output_paths)

    def _cleanup_preproc(self):
        """Disconnect preproc signals and clear worker/cancel state."""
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

            # Append a single row for this run
            self.metrics_table.append_result(
                meta,
                metrics_for_table,
                getattr(self.state, "benchmark_id", None),
            )
        except Exception as e:
            self.progress_panel.on_log(f"[UI] Result handling error: {e}")

    def _on_finished(self, result: Dict[str, Any]) -> None:
        """
        End-of-run cleanup and one-click artifacts download link activation.
        Expects the worker's payload to include 'run_id' and 'run_dir'.
        Falls back to AppState if needed.
        """
        self.run_controls.set_running(False)
        self.worker = None
        self.signals = None
        self.progress_panel.on_log("\u2705 Completed.")

        # ---- Activate the one-click download link (current run only) ----
        try:
            run_id = (result or {}).get("run_id") or getattr(self.state, "run_id", None)
            run_dir = (result or {}).get("run_dir") or getattr(self.state, "run_dir", None)
            if run_id and run_dir:
                from pathlib import Path
                self.download_link.show_for_run(str(run_id), Path(str(run_dir)))
                self.download_link.setVisible(True)
            else:
                # Optional: log why the link is not shown
                self.progress_panel.on_log("[UI] Download link not armed: missing run_id/run_dir")
        except Exception as e:
            self.progress_panel.on_log(f"[UI] Failed to arm download link: {e}")


    # ---------------- external API ----------------

    def on_task_changed(self) -> None:
        """Call this after TaskSelectScreen sets state.taskType."""
        try:
            self.metrics_table.set_task_type(self.state.taskType or "Detection")
        except Exception:
            pass
    
    def _domain_to_index(self, domain: str) -> int:
        """
        Resolve the tab index by domain string ("P1".."P4").
        We try by objectName first, then by visible text, otherwise default to 0.
        """
        try:
            from PyQt6.QtWidgets import QTabWidget
            tabs = getattr(self, "tabs", None)
            if not isinstance(tabs, QTabWidget):
                return 0
            d = (domain or "").strip()
            for i in range(tabs.count()):
                w = tabs.widget(i)
                if w and (w.objectName() == d or tabs.tabText(i) == d):
                    return i
        except Exception:
            pass
        return 0  # fallback


    def _select_domain_tab(self, domain: str) -> None:
        """
        Select the tab matching the given domain (P1..P4), if possible.
        Safe no-op on any failure.
        """
        try:
            idx = self._domain_to_index(domain)
            tabs = getattr(self, "tabs", None)
            if tabs is not None:
                tabs.setCurrentIndex(idx)
        except Exception:
            pass


    def sync_from_state(self) -> None:
        """
        Public entry point: refresh UI from AppState.
        Call this before showing the screen and whenever task/domain changes.
        """
        # 1) Ensure the task-specific UI (if you rebuild tabs per task)
        if hasattr(self, "on_task_changed"):
            try:
                # If your on_task_changed() already rebuilds tabs by state.taskType,
                # keep calling it; otherwise remove this call.
                self.on_task_changed()
            except Exception:
                pass

        # 2) Select the right domain tab (P1..P4)
        domain = getattr(self.state, "domain", "P1")
        self._select_domain_tab(domain)
