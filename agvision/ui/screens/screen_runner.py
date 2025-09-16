from __future__ import annotations
from __future__ import annotations

from typing import Optional, Dict, Any
from pathlib import Path
from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal, QThreadPool
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTabWidget, QSplitter, QMessageBox,
    QCheckBox, QHBoxLayout, QPushButton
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
# Optional:
# from ui.components.resources_panel import ResourcesPanel


class RunnerScreen(QWidget):
    """
    Main runner screen that assembles the left-hand inputs and right-hand outputs.

    Added feature:
      - 'Image Processing' button placed before the Benchmark selector.
      - Clicking it opens a small modal dialog (combo + Apply/Cancel).
      - Currently only 'None' exists, so Apply is disabled (by design).
      - The selection (None for now) is persisted into AppState and
        injected into the run config as a pipeline hook (stub).
    """

    # Screen-level signal so outer layers may listen if desired.
    # Emits Optional[str]; None means "no processing".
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

        # Tabs P1..P4 (domain selection)
        self.tabs = QTabWidget()
        for name in ("P1", "P2", "P3", "P4"):
            self.tabs.addTab(QWidget(), name)
        self.tabs.currentChanged.connect(self._on_domain_change)
        layout.addWidget(self.tabs)

        # Split: left = inputs, right = outputs
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_l = QVBoxLayout(left)
        right = QWidget()
        right_l = QVBoxLayout(right)

        # Left side — inputs
        self.model_uploader = ModelUploader(self.state)

        # NEW: Image Processing button (dialog-based), BEFORE the Benchmark picker
        self.image_proc_btn = QPushButton("Image Processing", self)
        self.image_proc_btn.clicked.connect(self._on_open_image_processing)

        self.benchmark_picker = BenchmarkPicker(self.state)
        self.run_controls = RunControls(self.state)
        self.run_controls.run_requested.connect(self._on_run)
        self.run_controls.stop_requested.connect(self._on_stop)

        left_l.addWidget(self.model_uploader)
        left_l.addWidget(self.image_proc_btn)   # <-- placed before benchmark (as requested)
        left_l.addWidget(self.benchmark_picker)
        left_l.addWidget(self.run_controls)
        left_l.addStretch(1)

        # Right side — outputs
        # Filter header above the table
        filter_bar = QWidget()
        hb = QHBoxLayout(filter_bar)
        hb.setContentsMargins(0, 0, 0, 0)
        self.chk_show_current_only = QCheckBox("Show only current benchmark")
        self.chk_show_current_only.setChecked(True)  # default per requirement
        self.chk_show_current_only.stateChanged.connect(self._on_filter_toggle)
        hb.addWidget(self.chk_show_current_only)
        hb.addStretch(1)

        self.progress_panel = ProgressPanel()
        self.metrics_table = MetricsTable(self.state)

        right_l.addWidget(self.progress_panel)
        right_l.addWidget(filter_bar)        # filter control over the table
        # Optional:
        # self.resources_panel = ResourcesPanel()
        # right_l.addWidget(self.resources_panel)
        right_l.addWidget(self.metrics_table)

        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)

        # Initialize table filter with current benchmark (if any)
        self.metrics_table.set_current_benchmark(self.state.benchmark_id)

        # Re-emit to outer layers and also handle locally
        self.image_process_requested.connect(self._process_image_hook)

    # ---------------------------
    # Domain / filtering handlers
    # ---------------------------

    @pyqtSlot(int)
    def _on_domain_change(self, idx: int) -> None:
        self.state.domain = ["P1", "P2", "P3", "P4"][idx]
        self.benchmark_picker.on_domain_changed()
        # When domain changes, current benchmark resets, so update table filter too
        self.metrics_table.set_current_benchmark(None)

    def _on_filter_toggle(self, _state: int) -> None:
        mode = "current" if self.chk_show_current_only.isChecked() else "all"
        self.metrics_table.set_filter_mode(mode)
        # Ensure the table knows what "current" benchmark is
        self.metrics_table.set_current_benchmark(self.state.benchmark_id)

    # ---------------------------
    # Image Processing UI
    # ---------------------------

    def _on_open_image_processing(self) -> None:
        """
        Open the modal dialog (combo + Apply/Cancel).
        With only 'None' available, Apply is disabled and no selection is accepted yet.
        """
        dlg = ImageProcessingDialog(parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            algo = dlg.selected_algorithm()  # Optional[str]
            # Emit to outer listeners (and to our own local hook via connection in _build).
            self.image_process_requested.emit(algo)

    def _process_image_hook(self, algorithm: object) -> None:
        """
        Persist the selection into AppState. None means 'no processing'.
        Also logs to the progress panel (best-effort).
        """
        self.state.image_processing_algorithm = algorithm if algorithm is not None else None
        self.state.image_processing_params = {}  # reserved for future params
        try:
            self.progress_panel.on_log(
                f"Image processing: {self.state.image_processing_algorithm or 'None'}"
            )
        except Exception:
            pass

    # ---------------------------
    # Run lifecycle
    # ---------------------------

    def _require_ready(self) -> bool:
            if not self.state.model_file:
                QMessageBox.warning(self, "Error", "Please upload a model first.")
                return False
            if not self.state.benchmark_yaml:
                QMessageBox.warning(self, "Error", "Please enter and load a Benchmark ID (YAML).")
                return False
            return True

    def _on_run(self) -> None:
        self.metrics_table.set_task_type(self.state.taskType or "Detection")

        if not self._require_ready():
            return
        if self.worker is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        # Reset outputs
        self.progress_panel.reset()

        # Resolve benchmark YAML from state (was set by the BenchmarkPicker)
        yaml_path = self.state.benchmark_yaml

        # Build auto_model dict from AppState (normalize format to lowercase)
        fmt = (self.state.model_format or "").strip().lower()
        if fmt in (".onnx",):
            fmt = "onnx"
        auto_model = {
            "format": fmt or "onnx",
            "path": self.state.model_file,  # normalized to 'weights' by build_appconfig
            "imgsz": 640,
        }

        # ---- domain mapping from tabs (P1..P4) to schema Domain enum
        dom_map = {"P1": "weeds", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
        dom = dom_map.get(self.state.domain, "plant_disease")

        # UI overrides (device/batch etc.) + domain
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
        self.signals.error.connect(self.progress_panel.on_log)  # <--- show tracebacks
        self.signals.finished.connect(self._on_finished)

        QThreadPool.globalInstance().start(self.worker)

        self.run_controls.set_running(True)
        self.metrics_table.set_current_benchmark(self.state.benchmark_id)
        self.metrics_table.set_filter_mode(
            "current" if self.chk_show_current_only.isChecked() else "all"
       )

    def _on_stop(self) -> None:
        if self.worker is not None:
            self.cancel.set()
            self.progress_panel.on_log("\u23F9 Stop requested…")

    def _on_finished(self, result: Dict[str, Any]) -> None:
        self.run_controls.set_running(False)
        self.worker = None
        self.signals = None

        metrics = result.get("metrics", {})
        meta = {
            "model": self.state.model_file,
            "format": self.state.model_format or "?",
            "arch": self.state.model_arch or "?",
        }
        # Append with benchmark_id (stored internally; not shown as a column)
        self.metrics_table.append_result(meta, metrics, benchmark_id=self.state.benchmark_id)
        self.progress_panel.on_log("\u2705 Completed.")

    def on_task_changed(self) -> None:
        """Call this after TaskSelectScreen sets state.taskType."""
        try:
            self.metrics_table.set_task_type(self.state.taskType or "Detection")
        except Exception:
            pass
