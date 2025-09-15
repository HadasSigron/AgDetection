from __future__ import annotations

from typing import Optional, Dict, Any
from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal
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
from agvision.ui.workers.eval_worker import EvalWorker, WorkerSignals
from agvision.core.background.cancel_token import CancelToken
from agvision.ui.components.image_processing_dialog import ImageProcessingDialog
# Optional:
# from ui.components.resources_panel import ResourcesPanel

from PyQt6.QtCore import QThreadPool
import threading
import os
import cv2
from agvision.ui.workers.preproc_worker import PreprocWorker   # וורקר ה-preproc שלך
from agvision.core.preprocessors.registry import get_algorithm   # לקבל את האלגוריתם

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
        self._preproc_cancel_event: Optional[threading.Event] = None
        self._preproc_worker = None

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
        if not self.state.benchmark_id:
            QMessageBox.warning(self, "Error", "Please enter and load a Benchmark ID.")
            return False
        return True

    def _start_eval_worker(self, dataset: Dict[str, Any], config: Dict[str, Any]):
        """
        Start the EvalWorker with a standard pattern:
          - create CancelToken for eval,
          - instantiate EvalWorker,
          - connect signals,
          - start the worker and flip UI-run state.
        """
        # create cancel token for eval
        self.cancel = CancelToken()
        self.worker = EvalWorker(dataset, config, self.cancel)
        self.signals = self.worker.signals
        self.signals.progress.connect(self.progress_panel.on_progress)
        self.signals.log.connect(self.progress_panel.on_log)
        self.signals.finished.connect(self._on_finished)
        self.worker.start()
        self.run_controls.set_running(True)
        # optional status message
        try:
            self.statusBar().showMessage("Running evaluation...")
        except Exception:
            # RunnerScreen may not have a statusBar method — ignore if absent
            pass

    def _on_run(self) -> None:
        if not self._require_ready():
            return
        if self.worker is not None or getattr(self, "_preproc_worker", None) is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

        # Reset outputs
        self.progress_panel.reset()

        # Build dataset/config placeholders (same כפי שהיה)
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
            # prepare dataset to hand to preproc: here we pass the benchmark id + domain,
            # but more commonly you'd pass actual images. Adjust _build_preproc_batch as needed.
            preproc_batch = self._build_preproc_batch_for_algorithm()
            if not preproc_batch:
                QMessageBox.warning(self, "No data", "No images available for preprocessing.")
                return

            # disable run controls while preprocessing
            self.run_controls.set_running(True)
            try:
                self.statusBar().showMessage("Running image preprocessing...")
            except Exception:
                pass

            # create cancel event for preproc
            self._preproc_cancel_event = threading.Event()

            # resolve alg instance from registry (if stored as name)
            try:
                alg = get_algorithm(self.state.image_processing_algorithm)
            except Exception:
                # if state stored an instance already, allow it
                alg = self.state.image_processing_algorithm

            # create and start PreprocWorker
            self._preproc_worker = PreprocWorker(
                alg=alg,
                batch=preproc_batch,
                config=config["image_processing"].get("params", {}),
                cancel_token=self._preproc_cancel_event,
                throttle_ms=50
            )
            # connect signals
            self._preproc_worker.signals.progress.connect(self.progress_panel.on_progress)
            self._preproc_worker.signals.finished.connect(self._on_preproc_finished)
            self._preproc_worker.signals.error.connect(self._on_preproc_error)

            # start in thread pool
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
        # simple extraction of output paths from items
        items = preproc_result.get("items", []) or []
        output_paths = []
        for it in items:
            if it.get("output_path"):
                output_paths.append(it["output_path"])
                continue
            img = it.get("output_image")
            if img is not None:
                # save to temp dir
                import tempfile, uuid
                out_dir = os.path.join(tempfile.gettempdir(), f"preproc_run_{uuid.uuid4().hex}")
                os.makedirs(out_dir, exist_ok=True)
                safe_id = "".join(c for c in it["id"] if c.isalnum() or c in ("_", "-"))[:64]
                out_path = os.path.join(out_dir, f"{safe_id}.png")
                cv2.imwrite(out_path, img)
                output_paths.append(out_path)

        # attach outputs to config and continue to eval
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

        # cleanup preproc state
        self._cleanup_preproc()

        # start eval worker now that preproc outputs exist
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
