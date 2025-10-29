from __future__ import annotations

from typing import Optional, Dict, Any
from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal, QThreadPool
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QTabWidget, QSplitter, QMessageBox,
    QCheckBox, QHBoxLayout, QPushButton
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
from agvision.ui.components.image_processing_dialog import ImageProcessingDialog
from agvision.ui.workers.preproc_worker import PreprocWorker
from agvision.core.preprocessing.registry import get_algorithm
# Optional:
# from ui.components.resources_panel import ResourcesPane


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
        self.worker: Optional[Any] = None  # Can be EvalWorker or APIEvalWorker
        self.signals: Optional[WorkerSignals] = None
        self._build()
        self._preproc_cancel_event: Optional[threading.Event] = None
        self._preproc_worker = None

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

        # Right: log + filter + table
        filter_bar = QWidget(); hb = QHBoxLayout(filter_bar)
        hb.setContentsMargins(0, 0, 0, 0)
        self.chk_show_current_only = QCheckBox("Show only current benchmark")
        self.chk_show_current_only.setChecked(True)
        self.chk_show_current_only.stateChanged.connect(self._on_filter_toggle)
        hb.addWidget(self.chk_show_current_only); hb.addStretch(1)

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
        fmt = (self.state.model_format or "").strip().lower()
        if fmt in (".onnx",):
            fmt = "onnx"
        auto_model = {
            "format": fmt or "onnx",
            "path": self.state.model_file,
            "imgsz": 640,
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
        self.metrics_table.set_filter_mode(
            "current" if self.chk_show_current_only.isChecked() else "all"
        )

    def _on_run(self) -> None:
        # Pick a default table layout until the worker returns the real task
        self.metrics_table.refresh_metric_keys_from_state()
        self.metrics_table.set_task_type(self.state.taskType or "Detection")

        if not self._require_ready():
            return
        if self.worker is not None or getattr(self, "_preproc_worker", None) is not None:
            QMessageBox.information(self, "Run in progress", "A run is already active.")
            return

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

    def get_selected_image_paths(self):
        """
        Get image paths from the currently loaded benchmark/dataset.
        Returns a list of absolute image paths.
        """
        try:
            if not self.state.benchmark_yaml:
                return []
            
            # Build config using the same approach as EvalWorker
            from agvision.ui.workers.eval_worker_merge import build_appconfig
            from agvision.core.datasets.factory import build_dataset_adapter
            
            # Provide a dummy model config to avoid validation errors
            # We only need the dataset, not the model
            dummy_model = {
                "format": "onnx",
                "path": "dummy.onnx",  # Will be ignored
            }
            
            bench_cfg = build_appconfig(
                benchmark_yaml=self.state.benchmark_yaml,
                auto_model=dummy_model,
                model_name=None,
                overrides=None
            )
            
            # Build dataset adapter
            dataset = build_dataset_adapter(bench_cfg)
            
            # Extract image paths from the dataset
            paths = []
            if hasattr(dataset, '_samples'):
                # For MaskSegmentationFolderAdapter and similar
                for s in dataset._samples:
                    paths.append(s.path)
            elif hasattr(dataset, 'image_paths'):
                paths = dataset.image_paths()
            else:
                # Fallback: iterate and collect paths
                for sample in dataset:
                    if 'path' in sample:
                        paths.append(sample['path'])
            
            return paths[:100]  # Limit to first 100 images for preprocessing
        except Exception as e:
            import logging
            logging.exception("Failed to get image paths from benchmark")
            return []

    def _build_preproc_batch_for_algorithm(self):
        """
        Build the batch that the preproc algorithm expects.
        Currently: read selected images (paths) and return list of dicts with id,image,meta.
        You may change this to match your dataset source.
        """
        paths = self.get_selected_image_paths()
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

    # ---------------- worker callbacks ----------------

    def _on_worker_result(self, payload: dict) -> None:
        """
        Called when EvalWorker emits the result payload:
          - switch table to correct task
          - normalize metric keys to table headers
          - append exactly one row
        """
        try:
            self.progress_panel.on_log(f"[DEBUG] Received result payload: {list(payload.keys())}")
            task = str(payload.get("task", self.state.taskType or "Segmentation"))
            raw_metrics = dict(payload.get("metrics", {}) or {})
            artifacts = dict(payload.get("artifacts", {}) or {})
            self.progress_panel.on_log(f"[DEBUG] Metrics: {raw_metrics}")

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

            # NOTE: append_result takes positional args (meta, metrics, benchmark_id)
            self.metrics_table.append_result(
                meta,
                metrics_for_table,
                getattr(self.state, "benchmark_id", None),
            )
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

    def on_task_changed(self) -> None:
        """Call this after TaskSelectScreen sets state.taskType."""
        try:
            self.metrics_table.set_task_type(self.state.taskType or "Detection")
        except Exception:
            pass
