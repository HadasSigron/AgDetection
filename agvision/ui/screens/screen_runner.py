from __future__ import annotations
from typing import Optional, Dict, Any
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTabWidget, QSplitter, QMessageBox, QCheckBox, QHBoxLayout

from ui.state.app_state import AppState
from ui.components.model_uploader import ModelUploader
from ui.components.benchmark_picker import BenchmarkPicker
from ui.components.run_controls import RunControls
from ui.components.progress_panel import ProgressPanel
from ui.components.metrics_table import MetricsTable
from ui.workers.eval_worker import EvalWorker, WorkerSignals
from core.background.cancel_token import CancelToken
# Optional:
# from ui.components.resources_panel import ResourcesPanel


class RunnerScreen(QWidget):
    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        self.cancel = CancelToken()
        self.worker: Optional[EvalWorker] = None
        self.signals: Optional[WorkerSignals] = None
        self._build()

    def _build(self):
        layout = QVBoxLayout(self)

        # Tabs P1..P4 (domain selection)
        self.tabs = QTabWidget()
        for name in ("P1", "P2", "P3", "P4"):
            self.tabs.addTab(QWidget(), name)
        self.tabs.currentChanged.connect(self._on_domain_change)
        layout.addWidget(self.tabs)

        # Split: left = inputs, right = outputs
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget(); left_l = QVBoxLayout(left)
        right = QWidget(); right_l = QVBoxLayout(right)

        # Left side — inputs
        self.model_uploader = ModelUploader(self.state)
        self.benchmark_picker = BenchmarkPicker(self.state)
        self.run_controls = RunControls(self.state)
        self.run_controls.run_requested.connect(self._on_run)
        self.run_controls.stop_requested.connect(self._on_stop)
        left_l.addWidget(self.model_uploader)
        left_l.addWidget(self.benchmark_picker)
        left_l.addWidget(self.run_controls)
        left_l.addStretch(1)

        # Right side — outputs
        # Filter header above the table
        filter_bar = QWidget()
        hb = QHBoxLayout(filter_bar); hb.setContentsMargins(0, 0, 0, 0)
        self.chk_show_current_only = QCheckBox("Show only current benchmark")
        self.chk_show_current_only.setChecked(True)  # default per requirement
        self.chk_show_current_only.stateChanged.connect(self._on_filter_toggle)
        hb.addWidget(self.chk_show_current_only)
        hb.addStretch(1)

        self.progress_panel = ProgressPanel()
        self.metrics_table = MetricsTable(self.state)

        right_l.addWidget(self.progress_panel)
        right_l.addWidget(filter_bar)        # <— new: filter control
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

    @pyqtSlot(int)
    def _on_domain_change(self, idx: int):
        self.state.domain = ["P1", "P2", "P3", "P4"][idx]
        self.benchmark_picker.on_domain_changed()

        # When domain changes, current benchmark resets, so update table filter too
        self.metrics_table.set_current_benchmark(None)

    def _on_filter_toggle(self, _state: int):
        mode = "current" if self.chk_show_current_only.isChecked() else "all"
        self.metrics_table.set_filter_mode(mode)

        # Ensure the table knows what "current" benchmark is
        self.metrics_table.set_current_benchmark(self.state.benchmark_id)

    def _require_ready(self) -> bool:
        if not self.state.model_file:
            QMessageBox.warning(self, "Error", "Please upload a model first.")
            return False
        if not self.state.benchmark_id:
            QMessageBox.warning(self, "Error", "Please enter and load a Benchmark ID.")
            return False
        return True

    def _on_run(self):
        if not self._require_ready():
            return
        if self.worker is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        # Reset outputs
        self.progress_panel.reset()

        # Build dataset/config placeholders
        dataset = {"benchmark_id": self.state.benchmark_id, "domain": self.state.domain}
        config = {
            "taskType": self.state.taskType,
            "device": self.state.device,
            "batch_size": self.state.batch_size,
            "metric_preset": self.state.metric_preset,
        }

        self.cancel = CancelToken()
        self.worker = EvalWorker(dataset, config, self.cancel)
        self.signals = self.worker.signals
        self.signals.progress.connect(self.progress_panel.on_progress)
        self.signals.log.connect(self.progress_panel.on_log)
        self.signals.finished.connect(self._on_finished)
        self.worker.start()
        self.run_controls.set_running(True)

        # Keep the table aligned with the currently selected benchmark
        self.metrics_table.set_current_benchmark(self.state.benchmark_id)
        self.metrics_table.set_filter_mode("current" if self.chk_show_current_only.isChecked() else "all")

    def _on_stop(self):
        if self.worker is not None:
            self.cancel.set()
            self.progress_panel.on_log("\u23F9 Stop requested…")

    def _on_finished(self, result: Dict[str, Any]):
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
