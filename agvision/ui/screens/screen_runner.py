# from __future__ import annotations

# import hashlib
# from datetime import datetime
# from pathlib import Path
# from typing import Optional, Dict, Any, List
# import threading
# import os
# import cv2
# from ui.components.run_download_link import RunDownloadLink

# # Qt (PyQt6 preferred)
# from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal, QThreadPool
# from PyQt6.QtWidgets import (
#     QWidget, QVBoxLayout, QTabWidget, QSplitter, QMessageBox,
#     QHBoxLayout, QPushButton, QComboBox, QCheckBox
# )

# from agvision.ui.state.app_state import AppState
# from agvision.ui.components.model_uploader import ModelUploader
# from agvision.ui.components.benchmark_picker import BenchmarkPicker
# from agvision.ui.components.run_controls import RunControls
# from agvision.ui.components.progress_panel import ProgressPanel
# from agvision.ui.components.metrics_table import MetricsTable
# from agvision.ui.workers.api_worker import create_worker
# from agvision.ui.components.settings_panel import SettingsPanel
# from agvision.ui.components.resources_panel import ResourcesPanel
# from agvision.ui.workers.eval_worker import EvalWorker, WorkerSignals
# from agvision.ui.workers.preproc_worker import PreprocWorker
# from agvision.core.preprocessing.registry import get_algorithm
# from agvision.ui.components.image_processing_dialog import ImageProcessingDialog
# from agvision.core.background.cancel_token import CancelToken

# # UI talks only with RunnerAPI (no DB client in UI)
# from agvision.core.runners.api import RunnerAPI
# from PyQt6.QtCore import pyqtSlot


# def _segmentation_aliases() -> dict[str, str]:
#     return {
#         "miou": "mIoU",
#         "mean_iou": "mIoU",
#         "pixel_accuracy": "Pixel Accuracy",
#         "pa": "Pixel Accuracy",
#         "dice": "Dice/F1",
#         "dice_f1": "Dice/F1",
#         "f1": "Dice/F1",
#         "precision": "Precision",
#         "recall": "Recall",
#     }


# def _normalize_metrics_for_table(task: str, metrics: dict, artifacts: dict) -> dict[str, Any]:
#     """Map runner metric keys -> the exact headers used by MetricsTable."""
#     task = (task or "").lower()
#     src = dict(metrics or {})
#     out: dict[str, Any] = {}

#     duration = src.get("duration")
#     if task == "segmentation":
#         alias = _segmentation_aliases()
#         for k, v in src.items():
#             if k == "duration":
#                 continue
#             dk = alias.get(str(k).lower())
#             if dk is None:
#                 dk = k if any(c.isupper() for c in str(k)) else str(k).replace("_", " ").title()
#             out[dk] = v
#     else:
#         out.update(src)

#     if duration is not None:
#         out["duration"] = duration
#     return out


# def _sha256_file(path: str, chunk: int = 1024 * 1024) -> Optional[str]:
#     """Return SHA256 of a file content. If file not accessible, return None."""
#     try:
#         h = hashlib.sha256()
#         with open(path, "rb") as f:
#             while True:
#                 b = f.read(chunk)
#                 if not b:
#                     break
#                 h.update(b)
#         return h.hexdigest()
#     except Exception:
#         return None


# def _seconds_between(started_at: Any, completed_at: Any) -> Optional[float]:
#     """Compute runtime seconds from timestamp fields if available."""
#     try:
#         if not started_at or not completed_at:
#             return None
#         if isinstance(started_at, str):
#             started_at = datetime.fromisoformat(started_at)
#         if isinstance(completed_at, str):
#             completed_at = datetime.fromisoformat(completed_at)
#         return max(0.0, (completed_at - started_at).total_seconds())
#     except Exception:
#         return None


# class RunnerScreen(QWidget):
#     """
#     Main runner screen.
#     UI remains thin: all DB flows via RunnerAPI / business layer.
#     """

#     image_process_requested = pyqtSignal(object)

#     def __init__(self, state: AppState, parent: Optional[QWidget] = None):
#         super().__init__(parent)
#         self.state = state
#         if not hasattr(self.state, "runner") or self.state.runner is None:
#             self.state.runner = RunnerAPI()  # inject shared service once

#         self.cancel = CancelToken()
#         self.worker: Optional[Any] = None  # EvalWorker or API worker
#         self.signals: Optional[WorkerSignals] = None
#         self.thread_pool = QThreadPool.globalInstance()  # QRunnable executor

#         self._preproc_cancel_event: Optional[threading.Event] = None
#         self._preproc_worker: Optional[PreprocWorker] = None

#         self._build()

#     def _build(self) -> None:
#         layout = QVBoxLayout(self)

#         # Tabs per domain
#         self.tabs = QTabWidget()
#         domain_names = {
#             "P1": "Weed",
#             "P2": "Plant Disease",
#             "P3": "Fruit",
#             "P4": "Low-altitude Drone Imagery"
#         }
#         for code, name in domain_names.items():
#             tab = QWidget()
#             self.tabs.addTab(tab, f"{code} — {name}")
#         self.tabs.currentChanged.connect(self._on_domain_change)
#         layout.addWidget(self.tabs)

#         # Split: left inputs, right outputs
#         split = QSplitter(Qt.Orientation.Horizontal)
#         left = QWidget(); left_l = QVBoxLayout(left)
#         right = QWidget(); right_l = QVBoxLayout(right)

#         # Left controls
#         self.model_uploader = ModelUploader(self.state)
#         self.image_proc_btn = QPushButton("Image Processing", self)
#         self.image_proc_btn.clicked.connect(self._on_open_image_processing)
#         self.settings_btn = QPushButton("⚙️ Evaluation Settings", self)
#         self.settings_btn.clicked.connect(self._on_open_settings)
#         self.benchmark_picker = BenchmarkPicker(self.state)
#         self.run_controls = RunControls(self.state)
#         self.run_controls.run_requested.connect(self._on_run)
#         self.run_controls.stop_requested.connect(self._on_stop)
#         self.resources_panel = ResourcesPanel()

#         left_l.addWidget(self.model_uploader)
#         left_l.addWidget(self.image_proc_btn)
#         left_l.addWidget(self.settings_btn)
#         left_l.addWidget(self.benchmark_picker)
#         left_l.addWidget(self.run_controls)
#         left_l.addWidget(self.resources_panel)
#         left_l.addStretch(1)

#         # Right: log + view selector + table
#         filter_bar = QWidget(); hb = QHBoxLayout(filter_bar)
#         hb.setContentsMargins(0, 0, 0, 0)

#         self.cmb_view = QComboBox()
#         self.cmb_view.addItems(["All jobs of selected model", "Latest job per model"])
#         self.cmb_view.currentIndexChanged.connect(self._on_view_changed)
#         hb.addWidget(self.cmb_view)
#         hb.addStretch(1)
#         self.chk_show_current_only = QCheckBox("Show only current benchmark")
#         self.chk_show_current_only.setChecked(True)
#         self.chk_show_current_only.stateChanged.connect(self._on_filter_toggle)
#         hb.addWidget(self.chk_show_current_only); hb.addStretch(1)
#         self.download_link = RunDownloadLink(self)
#         self.download_link.setVisible(False)
#         right_l.addWidget(self.download_link)
#         self.progress_panel = ProgressPanel()
#         self.metrics_table = MetricsTable(self.state)
#         self.metrics_table.set_filter_mode("current")
#         self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))

#         right_l.addWidget(self.progress_panel)
#         right_l.addWidget(filter_bar)
#         right_l.addWidget(self.metrics_table)

#         split.addWidget(left); split.addWidget(right)
#         split.setStretchFactor(0, 0); split.setStretchFactor(1, 1)
#         layout.addWidget(split, 1)

#         self.image_process_requested.connect(self._process_image_hook)

#     @pyqtSlot(int)
#     def _on_domain_change(self, idx: int) -> None:
#         self.state.domain = ["P1", "P2", "P3", "P4"][idx]
#         self.benchmark_picker.on_domain_changed()
#         self.metrics_table.set_current_benchmark(None)
#         self._refresh_metrics_view()

#     def _on_view_changed(self, _idx: int) -> None:
#         self._refresh_metrics_view()

#     def _on_open_image_processing(self) -> None:
#         dlg = ImageProcessingDialog(parent=self)
#         if dlg.exec() == dlg.DialogCode.Accepted:
#             algo = dlg.selected_algorithm()
#             self.image_process_requested.emit(algo)

#     def _on_open_settings(self) -> None:
#         try:
#             from PyQt6.QtWidgets import QDialog, QVBoxLayout, QDialogButtonBox
#         except Exception:
#             from PyQt5.QtWidgets import QDialog, QVBoxLayout, QDialogButtonBox

#         dialog = QDialog(self)
#         dialog.setWindowTitle("Evaluation Settings")
#         dialog.setModal(True)
#         dialog.resize(600, 400)
#         layout = QVBoxLayout(dialog)
#         settings_panel = SettingsPanel()
#         layout.addWidget(settings_panel)
#         button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
#         button_box.rejected.connect(dialog.reject)
#         layout.addWidget(button_box)
#         dialog.exec()

#     def _process_image_hook(self, algorithm: object) -> None:
#         self.state.image_processing_algorithm = algorithm if algorithm is not None else None
#         self.state.image_processing_params = {}
#         try:
#             self.progress_panel.on_log(f"Image processing: {self.state.image_processing_algorithm or 'None'}")
#         except Exception:
#             pass

#     @pyqtSlot(int)
#     def _on_filter_toggle(self, _state: int) -> None:
#         """
#         Toggle the metrics table scope based on the checkbox state.
#         When checked: show rows only for the current benchmark.
#         When unchecked: show rows from all benchmarks.
#         """
#         mode = "current" if self.chk_show_current_only.isChecked() else "all"
#         # Defensive guard in case MetricsTable API changes:
#         if hasattr(self.metrics_table, "set_filter_mode"):
#             self.metrics_table.set_filter_mode(mode)
#         if hasattr(self.metrics_table, "set_current_benchmark"):
#             self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))

#     # ---------------- run lifecycle ----------------

#     def _require_ready(self) -> bool:
#         if not self.state.model_file:
#             QMessageBox.warning(self, "Error", "Please upload a model first.")
#             return False
#         if not self.state.benchmark_yaml:
#             QMessageBox.warning(self, "Missing benchmark", "Select and load a Benchmark before running.")
#             return False
#         return True
# #to check
#     def _maybe_update_model_signature(self) -> None:
#         path = getattr(self.state, "model_file", None)
#         self.state.model_signature = _sha256_file(path) if path else None
# #todo

#     # ---------- NEW: ensure model registration in DB ----------
#     def _ensure_model_registered(self) -> Optional[str]:
#         """
#         Ensure the current model is registered in DB and return model_id (or None on failure).
#         Minimal and safe: does not change existing run logic; only registers if missing.
#         """
#         weights_path = getattr(self.state, "model_file", None)
#         # Handle both enum and string for format
#         fmt_raw = getattr(self.state, "model_format", None) or ""
#         if hasattr(fmt_raw, "value"):
#             fmt_str = str(fmt_raw.value).lower()
#         else:
#             fmt_str = str(fmt_raw).lower() if fmt_raw else ""
#         arch_name = getattr(self.state, "model_arch", None) or (Path(weights_path).stem if weights_path else None)
#         if not weights_path or not fmt_str:
#             return None
#         try:
#             db = DBClient()
#             reg = ModelRegistry(db)
#             # Map enums defensively
#             try:
#                 task_raw = self.state.taskType or "detection"
#                 if hasattr(task_raw, "value"):
#                     task_str = task_raw.value
#                 else:
#                     task_str = str(task_raw).lower()
#                 task_val = TaskType(task_str)
#             except Exception:
#                 task_val = TaskType.detection
#             try:
#                 dom_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
#                 domain_val = Domain(dom_map.get(self.state.domain, "plant_disease"))
#             except Exception:
#                 domain_val = Domain.plant_disease
#             fmt_enum = fmt_str if hasattr(fmt_str, "value") else ModelFormat(fmt_str)

#             model_id = reg.ensure_registered(
#                 name=arch_name or Path(weights_path).stem,
#                 format=fmt_enum,
#                 task=task_val,
#                 domain=domain_val,
#                 weights_path=Path(weights_path),
#                 extra_metadata={"source": "ui.run_click"}
#             )
#             return model_id
#         except Exception:
#             return None

#     def _start_eval_worker(self):
#         """
#         Start the EvalWorker with a standard pattern:
#           - create CancelToken for eval,
#           - instantiate EvalWorker,
#           - connect signals,
#           - start the worker and flip UI-run state.
#         """
        
#         yaml_path = self.state.benchmark_yaml

#         # Auto-model from AppState
#         # Handle both enum (ModelFormat.onnx) and string ('onnx')
#         fmt_raw = self.state.model_format or ""
#         if hasattr(fmt_raw, "value"):
#             # It's an enum, extract the value
#             fmt = str(fmt_raw.value).strip().lower()
#         else:
#             # It's already a string
#             fmt = str(fmt_raw).strip().lower()
#         if fmt in (".onnx",):
#             fmt = "onnx"
#         auto_model = {
#             "format": (self.state.model_format or "").strip().lower() or "onnx",
#             "path": self.state.model_file,
#             "imgsz": 640,
#         }

#         # Domain override from tabs
#         dom_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
#         dom = dom_map.get(self.state.domain, "plant_disease")

#         dev = (self.state.device or "Auto").strip().lower()
#         dev = "auto" if dev == "auto" else ("cpu" if dev == "cpu" else "gpu")
#         overrides = {
#             "domain": dom,
#             "eval": {
#                 "device": dev,
#                 "batch_size": int(self.state.batch_size or 2),
#             }
#         }

#         # NEW: register model and inject model_id into overrides (so JOBS can be persisted)
#         model_id = self._ensure_model_registered()
#         if model_id:
#             overrides.setdefault("model", {})
#             overrides["model"]["id"] = model_id
#             if getattr(self.state, "benchmark_id", None):
#                 overrides.setdefault("benchmark", {})
#                 overrides["benchmark"]["id"] = str(self.state.benchmark_id)
#             try:
#                 self.progress_panel.on_log(f"[UI] Model ensured in DB (id: {model_id})")
#             except Exception:
#                 pass
#         else:
#             try:
#                 self.progress_panel.on_log("[UI] Warning: model_id missing; job may not be saved to DB.")
#             except Exception:
#                 pass

#         self.cancel = CancelToken()
        
#         # Use worker (tries API first, falls back to local automatically)
#         self.progress_panel.on_log("Starting evaluation (API with local fallback)...")

#         self.worker = create_worker(
#             benchmark_yaml=str(yaml_path),
#             auto_model=auto_model,
#             overrides=overrides,
#             cancel_token=self.cancel,
#             force_local=self._is_local_mode_forced(),
#         )
#         self.signals = self.worker.signals
#         self.signals.progress.connect(self.progress_panel.on_progress)
#         self.signals.message.connect(self.progress_panel.on_log)
#         self.signals.error.connect(self.progress_panel.on_log)
#         self.signals.result.connect(self._on_worker_result)
#         self.signals.finished.connect(self._on_finished)
#         QThreadPool.globalInstance().start(self.worker)

#         self.run_controls.set_running(True)
#         self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
#         self.metrics_table.set_filter_mode("current")

#     def _on_run(self) -> None:
#         self.metrics_table.refresh_metric_keys_from_state()
#         self.metrics_table.set_task_type(self.state.taskType or "Detection")

#         if not self._require_ready():
#             return
#         if self.worker is not None or getattr(self, "_preproc_worker", None) is not None:
#             QMessageBox.information(self, "Run in progress", "A run is already active.")
#             return

#         self._maybe_update_model_signature()
#         self.progress_panel.reset()
#         if self.state.image_processing_algorithm:
#             preproc_batch = self._build_preproc_batch_for_algorithm()
#             if not preproc_batch:
#                 QMessageBox.warning(self, "No data", "No images available for preprocessing.")
#                 return
#             self._run_preproc_then_eval(preproc_batch)
#             return

#         self._start_eval_worker()

#     def _run_preproc_then_eval(self, preproc_batch: List[Dict[str, Any]]):
#         self.run_controls.set_running(True)
#         try:
#             self.statusBar().showMessage("Running image preprocessing...")
#         except Exception:
#             pass

#         self._preproc_cancel_event = threading.Event()
#         try:
#             alg = get_algorithm(self.state.image_processing_algorithm)
#         except Exception:
#             alg = self.state.image_processing_algorithm

#         self._preproc_worker = PreprocWorker(
#             alg=alg,
#             batch=preproc_batch,
#             config=dict(self.state.image_processing_params or {}),
#             cancel_token=self._preproc_cancel_event,
#             throttle_ms=50
#         )
#         self._preproc_worker.signals.progress.connect(self.progress_panel.on_progress)
#         self._preproc_worker.signals.finished.connect(self._on_preproc_finished)
#         self._preproc_worker.signals.error.connect(self._on_preproc_error)

#         QThreadPool.globalInstance().start(self._preproc_worker)

#     def _on_preproc_finished(self, preproc_result: Dict[str, Any]):
#         self._cleanup_preproc()
#         self._start_eval_worker()

#     def _on_worker_result(self, payload: dict) -> None:
#         try:
#             task = str(payload.get("task", self.state.taskType or "Segmentation"))
#             raw_metrics = dict(payload.get("metrics", {}) or {})
#             artifacts = dict(payload.get("artifacts", {}) or {})

#             self.metrics_table.set_task_type(task)
#             metrics_for_table = _normalize_metrics_for_table(task, raw_metrics, artifacts)
#             meta = {"model": self.state.model_file, "format": self.state.model_format or "?", "arch": self.state.model_arch or "?"}
#             self.metrics_table.append_result(meta, metrics_for_table, getattr(self.state, "benchmark_id", None))
#             self._refresh_metrics_view()

#         except Exception as e:
#             self.progress_panel.on_log(f"[UI] Result handling error: {e}")

#     def _on_finished(self, _result: Dict[str, Any]) -> None:
#         self.run_controls.set_running(False)
#         self.worker = None
#         self.signals = None
#         self.progress_panel.on_log("\u2705 Completed.")

#     def _is_local_mode_forced(self) -> bool:
#         """Check if local mode is explicitly forced."""
#         import os
#         env_setting = os.getenv("AGVISION_USE_API", "auto").lower()
#         return env_setting in ("false", "0", "no", "local")

#     def _latest_per_model(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
#         latest: dict[str, Dict[str, Any]] = {}
#         for r in rows:
#             mid = str(r.get("model_id"))
#             cur = latest.get(mid)
#             if not cur or (r.get("created_at") and r["created_at"] > cur.get("created_at")):
#                 latest[mid] = r
#         return sorted(latest.values(), key=lambda x: x.get("created_at"), reverse=True)

#     def _refresh_metrics_view(self) -> None:
#         self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
#         b_id = getattr(self.state, "benchmark_id", None)
#         if not b_id:
#             return
#         try:
#             runner: RunnerAPI = self.state.runner  # type: ignore
#             view_idx = self.cmb_view.currentIndex()
#             rows: List[Dict[str, Any]] = []
#             if view_idx == 0:
#                 m_id = self._resolve_db_model_id()
#                 rows = runner.list_jobs(model_id=m_id, benchmark_id=b_id) if m_id else []
#             else:
#                 rows = runner.list_latest_job_per_model_for_benchmark(b_id)

#             normalized = []
#             for r in rows:
#                 dur = _seconds_between(r.get("started_at"), r.get("completed_at"))
#                 meta = {"model": r.get("model_id", "?"), "format": "-", "arch": "-", "duration": dur if dur is not None else "-"}
#                 metrics = r.get("metrics", {}) or {}
#                 normalized.append({"meta": meta, "metrics": metrics, "benchmark": str(b_id)})

#             self.metrics_table.replace_with_history(normalized)

#             try:
#                 # Re-apply header state (ensures default Combined Score DESC if first time)
#                 self.metrics_table._restore_sort_state_or_default()
#             except Exception:
#                 pass

#             shown_before = len(self.metrics_table._filtered_rows())
#             self.progress_panel.on_log(
#                 f"[UI] history (jobs) loaded: {len(normalized)} rows (bench: {b_id}); visible: {shown_before}"
#             )
#             if shown_before == 0 and len(normalized) > 0:
#                 self.metrics_table.set_filter_mode("all")
#                 self.progress_panel.on_log("[UI] no rows under current filter → switched 'Results' view to: all")

#         except Exception as e:
#             try:
#                 self.progress_panel.on_log(f"[UI] history load error: {e}")
#             except Exception:
#                 pass
# #to check
#     def _build_eval_params(self, image_outputs: Optional[list[str]] = None) -> tuple[dict, dict]:
#         """
#         Build (auto_model, overrides) for EvalWorker in YAML mode, based on AppState.
#         """
#         # Auto-model from AppState
#         fmt = (self.state.model_format or "").strip().lower()
#         if fmt in (".onnx",):
#             fmt = "onnx"
#         auto_model = {
#             "format": fmt or "onnx",
#             "path": self.state.model_file,
#             "imgsz": int(getattr(self.state, "imgsz", 640) or 640),
#         }

#         # Domain override from tabs
#         dom_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
#         dom = dom_map.get(self.state.domain, "plant_disease")

#         # Device/batch overrides + domain
#         dev = (self.state.device or "Auto").strip().lower()
#         dev = "auto" if dev == "auto" else ("cpu" if dev == "cpu" else "gpu")

#         overrides: Dict[str, Any] = {
#             "domain": dom,
#             "eval": {
#                 "device": dev,
#                 "batch_size": int(self.state.batch_size or 2),
#             }
#         }
#         if image_outputs:
#             overrides["image_processing"] = {"outputs": list(image_outputs)}

#         return auto_model, overrides
# #ppp
# #to check
#     def _start_eval_worker(self, image_outputs: Optional[list[str]] = None) -> None:
#         """
#         Start the EvalWorker in YAML mode:
#           - build auto_model + overrides
#           - instantiate EvalWorker with benchmark_yaml
#           - connect signals
#           - submit to QThreadPool
#         """
#         self.cancel = CancelToken()

#         auto_model, overrides = self._build_eval_params(image_outputs=image_outputs)
#         self.worker = EvalWorker(
#             benchmark_yaml=str(self.state.benchmark_yaml),
#             auto_model=auto_model,
#             overrides=overrides,
#             cancel_token=self.cancel,
#         )
#         self.signals = self.worker.signals
#         self.signals.progress.connect(self.progress_panel.on_progress)
#         self.signals.message.connect(self.progress_panel.on_log)
#         self.signals.error.connect(self.progress_panel.on_log)
#         self.signals.result.connect(self._on_worker_result)
#         self.signals.finished.connect(self._on_finished)
#         # QRunnable starts via QThreadPool (never call .start() on QRunnable)
#         self.thread_pool.start(self.worker)

#         self.run_controls.set_running(True)
#         self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))
#         self.metrics_table.set_filter_mode(
#             "current" if self.chk_show_current_only.isChecked() else "all"
#         )

#         try:
#             # Optional status area (only if your window has it)
#             self.statusBar().showMessage("Running evaluation…")
#         except Exception:
#             pass

#     def _on_run(self) -> None:
#         # Default table layout until the worker returns the real task
#         self.metrics_table.refresh_metric_keys_from_state()
#         self.metrics_table.set_task_type(self.state.taskType or "Detection")

#         if not self._require_ready():
#             return
#         if self.worker is not None or getattr(self, "_preproc_worker", None) is not None:
#             QMessageBox.information(self, "Run in progress", "A run is already active.")
#             return

#         self._maybe_update_model_signature()
#         self.progress_panel.reset()
#         if self.state.image_processing_algorithm:
#             preproc_batch = self._build_preproc_batch_for_algorithm()
#             if not preproc_batch:
#                 QMessageBox.warning(self, "No data", "No images available for preprocessing.")
#                 return
#             self.run_controls.set_running(True)
#             try:
#                 self.statusBar().showMessage("Running image preprocessing…")
#             except Exception:
#                 pass

#             self._preproc_cancel_event = threading.Event()

#             # resolve algorithm instance
#             try:
#                 alg = get_algorithm(self.state.image_processing_algorithm)
#             except Exception:
#                 alg = self.state.image_processing_algorithm  # already an instance

#             self._preproc_worker = PreprocWorker(
#                 alg=alg,
#                 batch=preproc_batch,
#                 config=dict(self.state.image_processing_params or {}),
#                 cancel_token=self._preproc_cancel_event,
#                 throttle_ms=50
#             )
#             self._preproc_worker.signals.progress.connect(self.progress_panel.on_progress)
#             self._preproc_worker.signals.finished.connect(self._on_preproc_finished)
#             self._preproc_worker.signals.error.connect(self._on_preproc_error)

#             self.thread_pool.start(self._preproc_worker)
#             return

#         # Otherwise: start eval directly
#         self._start_eval_worker(image_outputs=None)

#     def _build_preproc_batch_for_algorithm(self):
#         """
#         Build the batch that the preproc algorithm expects.
#         Currently: read selected images (paths) and return list of dicts with id,image,meta.
#         Adjust to match your dataset source if needed.
#         """
#         paths = getattr(self, "get_selected_image_paths", lambda: [])()
#         if not paths:
#             QMessageBox.warning(self, "No images", "No selected image paths available for preprocessing.")
#             return []
#         batch = []
#         for i, p in enumerate(paths):
#             img = cv2.imread(p)
#             if img is None:
#                 continue
#             batch.append({"id": os.path.basename(p), "image": img, "meta": {"src": p}})
#         return batch

#     def _on_preproc_error(self, tb_or_msg):
#         QMessageBox.critical(self, "Preprocessing error", str(tb_or_msg))
#         self.run_controls.set_running(False)
#         self._cleanup_preproc()

#     def _on_preproc_finished(self, preproc_result: Dict[str, Any]):

#         """
#         Called when preproc finishes.
#         Extract output paths (or save images) and start EvalWorker with these outputs.
#         """
#         items = preproc_result.get("items", []) or []
#         output_paths: list[str] = []
#         for it in items:
#             if it.get("output_path"):
#                 output_paths.append(it["output_path"])
#                 continue
#             img = it.get("output_image")
#             if img is not None:
#                 import tempfile, uuid
#                 out_dir = os.path.join(tempfile.gettempdir(), f"preproc_run_{uuid.uuid4().hex}")
#                 os.makedirs(out_dir, exist_ok=True)
#                 safe_id = "".join(c for c in it.get("id", "img") if c.isalnum() or c in ("_", "-"))[:64]
#                 out_path = os.path.join(out_dir, f"{safe_id}.png")
#                 cv2.imwrite(out_path, img)
#                 output_paths.append(out_path)

#         self._cleanup_preproc()
#         self._start_eval_worker(image_outputs=output_paths)

#     def _cleanup_preproc(self):
#         """Disconnect preproc signals and clear worker/cancel state."""
#         try:
#             if getattr(self, "_preproc_worker", None):
#                 sigs = getattr(self._preproc_worker, "signals", None)
#                 if sigs:
#                     try:
#                         sigs.progress.disconnect(self.progress_panel.on_progress)
#                     except Exception:
#                         pass
#                     try:
#                         sigs.finished.disconnect(self._on_preproc_finished)
#                     except Exception:
#                         pass
#                     try:
#                         sigs.error.disconnect(self._on_preproc_error)
#                     except Exception:
#                         pass
#         except Exception:
#             pass

#         self._preproc_cancel_event = None
#         self._preproc_worker = None

#     def _on_stop(self) -> None:
#         if getattr(self, "_preproc_cancel_event", None):
#             try:
#                 self._preproc_cancel_event.set()
#                 self.progress_panel.on_log("\u23F9 Preprocessing stop requested…")
#             except Exception:
#                 pass
#         if self.worker is not None:
#             self.cancel.set()
#             self.progress_panel.on_log("\u23F9 Evaluation stop requested…")

#     def _on_worker_result(self, payload: dict) -> None:
#         try:
#             self.progress_panel.on_log(f"[DEBUG] Received result payload: {list(payload.keys())}")
#             task = str(payload.get("task", self.state.taskType or "Segmentation"))
#             raw_metrics = dict(payload.get("metrics", {}) or {})
#             artifacts = dict(payload.get("artifacts", {}) or {})
#             self.progress_panel.on_log(f"[DEBUG] Metrics: {{'metrics': {raw_metrics}, 'artifacts': {artifacts}}}")

#             self.metrics_table.set_task_type(task)
#             metrics_for_table = _normalize_metrics_for_table(task, raw_metrics, artifacts)

#             # Handle enum vs string for format display
#             fmt_display = self.state.model_format or "?"
#             if hasattr(fmt_display, "value"):
#                 fmt_display = fmt_display.value
            
#             meta = {
#                 "model": self.state.model_file,
#                 "format": fmt_display,
#                 "arch": self.state.model_arch or "?",
#             }

#             self.metrics_table.append_result(
#                 meta,
#                 metrics_for_table,
#                 getattr(self.state, "benchmark_id", None),
#             )

#             self._refresh_metrics_view()


#             # Meta columns
#             meta = {
#                 "model": self.state.model_file,
#                 "format": self.state.model_format or "?",
#                 "arch": self.state.model_arch or "?",
#             }

#             # Append a single row for this run
#             self.metrics_table.append_result(
#                 meta,
#                 metrics_for_table,
#                 getattr(self.state, "benchmark_id", None),
#             )
#         except Exception as e:
#             self.progress_panel.on_log(f"[UI] Result handling error: {e}")

#     def _on_finished(self, result: Dict[str, Any]) -> None:
#         """
#         End-of-run cleanup and one-click artifacts download link activation.
#         Expects the worker's payload to include 'run_id' and 'run_dir'.
#         Falls back to AppState if needed.
#         """
#         self.run_controls.set_running(False)
#         self.worker = None
#         self.signals = None
#         self.progress_panel.on_log("\u2705 Completed.")


#         # ---- Activate the one-click download link (current run only) ----
#         try:
#             run_id = (result or {}).get("run_id") or getattr(self.state, "run_id", None)
#             run_dir = (result or {}).get("run_dir") or getattr(self.state, "run_dir", None)
#             if run_id and run_dir:
#                 from pathlib import Path
#                 self.download_link.show_for_run(str(run_id), Path(str(run_dir)))
#                 self.download_link.setVisible(True)
#             else:
#                 # Optional: log why the link is not shown
#                 self.progress_panel.on_log("[UI] Download link not armed: missing run_id/run_dir")
#         except Exception as e:
#             self.progress_panel.on_log(f"[UI] Failed to arm download link: {e}")


#     # ---------------- external API ----------------

#     def _get_server_url(self) -> str:
#         """Get server URL from configuration."""
#         import os
#         return os.getenv("AGVISION_SERVER_URL", "http://localhost:8000")


#     def _resolve_db_model_id(self) -> Optional[str]:
#         try:
#             runner: RunnerAPI = self.state.runner  # type: ignore
#             if getattr(self.state, "model_file", None):
#                 mid = runner.get_model_id_by_path(self.state.model_file)
#                 if mid:
#                     return mid
#             if getattr(self.state, "model_name", None):
#                 mid = runner.get_model_id_by_name(self.state.model_name)
#                 if mid:
#                     return mid
#         except Exception:
#             pass

    
#     def _domain_to_index(self, domain: str) -> int:
#         """
#         Resolve the tab index by domain string ("P1".."P4").
#         We try by objectName first, then by visible text, otherwise default to 0.
#         """
#         try:
#             from PyQt6.QtWidgets import QTabWidget
#             tabs = getattr(self, "tabs", None)
#             if not isinstance(tabs, QTabWidget):
#                 return 0
#             d = (domain or "").strip()
#             for i in range(tabs.count()):
#                 w = tabs.widget(i)
#                 if w and (w.objectName() == d or tabs.tabText(i) == d):
#                     return i
#         except Exception:
#             pass
#         return 0  # fallback


#     def _select_domain_tab(self, domain: str) -> None:
#         """
#         Select the tab matching the given domain (P1..P4), if possible.
#         Safe no-op on any failure.
#         """
#         try:
#             idx = self._domain_to_index(domain)
#             tabs = getattr(self, "tabs", None)
#             if tabs is not None:
#                 tabs.setCurrentIndex(idx)
#         except Exception:
#             pass


#     def sync_from_state(self) -> None:
#         """
#         Public entry point: refresh UI from AppState.
#         Call this before showing the screen and whenever task/domain changes.
#         """
#         # 1) Ensure the task-specific UI (if you rebuild tabs per task)
#         if hasattr(self, "on_task_changed"):
#             try:
#                 # If your on_task_changed() already rebuilds tabs by state.taskType,
#                 # keep calling it; otherwise remove this call.
#                 self.on_task_changed()
#             except Exception:
#                 pass

#         # 2) Select the right domain tab (P1..P4)
#         domain = getattr(self.state, "domain", "P1")
#         self._select_domain_tab(domain)


from __future__ import annotations

import hashlib
import threading
import os
import cv2
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

# Qt
from PyQt6.QtCore import Qt, pyqtSlot, pyqtSignal, QThreadPool
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QTabWidget,
    QSplitter,
    QMessageBox,
    QHBoxLayout,
    QPushButton,
    QComboBox,
    QLabel,
)

from agvision.ui.state.app_state import AppState
from agvision.ui.components.model_uploader import ModelUploader
from agvision.ui.components.benchmark_picker import BenchmarkPicker
from agvision.ui.components.run_controls import RunControls
from agvision.ui.components.progress_panel import ProgressPanel
from agvision.ui.components.metrics_table import MetricsTable
from agvision.ui.components.settings_panel import SettingsPanel
from agvision.ui.components.resources_panel import ResourcesPanel
from agvision.ui.components.image_processing_dialog import ImageProcessingDialog
from agvision.ui.components.run_download_link import RunDownloadLink

from agvision.ui.workers.eval_worker import EvalWorker, WorkerSignals
from agvision.ui.workers.preproc_worker import PreprocWorker
from agvision.ui.workers.api_worker import create_worker

from agvision.core.preprocessing.registry import get_algorithm
from agvision.core.background.cancel_token import CancelToken

# UI talks only with RunnerAPI / gateway-style facade
from agvision.core.runners.api import RunnerAPI


# ------------------------- helpers -------------------------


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
    Keeps your original behavior + aliases for segmentation metrics.
    """
    task = (task or "").lower()
    src = dict(metrics or {})
    out: dict[str, Any] = {}

    duration = src.get("duration") or artifacts.get("runtime_sec")
    if task == "segmentation":
        alias = _segmentation_aliases()
        for k, v in src.items():
            if k == "duration":
                continue
            dk = alias.get(str(k).lower())
            if dk is None:
                dk = (
                    k
                    if any(c.isupper() for c in str(k))
                    else str(k).replace("_", " ").title()
                )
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


# ------------------------- main widget -------------------------


class RunnerScreen(QWidget):
    """
    Main runner screen.

    • Uses your orchestration style (thin UI, business logic in runners/gateway).
    • Uses her extras: preproc pipeline, API/local fallback worker, download link.
    • History is ALWAYS restricted to the current benchmark.
    • View combo lets you choose:
        - All jobs of selected model (for current benchmark)
        - Latest job per model (for current benchmark)
    """

    image_process_requested = pyqtSignal(object)

    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state

        # Attach shared RunnerAPI facade once
        if not hasattr(self.state, "runner") or self.state.runner is None:
            self.state.runner = RunnerAPI()

        self.cancel = CancelToken()
        self.worker: Optional[Any] = None
        self.signals: Optional[WorkerSignals] = None

        self.thread_pool = QThreadPool.globalInstance()

        self._preproc_cancel_event: Optional[threading.Event] = None
        self._preproc_worker: Optional[PreprocWorker] = None

        self._build()

    # ------------------------- UI build -------------------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)

        # Tabs by domain (P1..P4)
        self.tabs = QTabWidget()
        domain_names = {
            "P1": "Weed",
            "P2": "Plant Disease",
            "P3": "Fruit",
            "P4": "Low-altitude Drone Imagery",
        }
        for code, name in domain_names.items():
            tab = QWidget()
            tab.setObjectName(code)
            self.tabs.addTab(tab, f"{code} — {name}")
        self.tabs.currentChanged.connect(self._on_domain_change)
        layout.addWidget(self.tabs)

        # Split: left controls, right outputs
        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_l = QVBoxLayout(left)
        right = QWidget()
        right_l = QVBoxLayout(right)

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

        # Right filter bar: view selector (per-model / latest-per-model),
        # always scoped to current benchmark.
        filter_bar = QWidget()
        hb = QHBoxLayout(filter_bar)
        hb.setContentsMargins(0, 0, 0, 0)

        self.cmb_view = QComboBox()
        self.cmb_view.addItems(
            [
                "All jobs of selected model",
                "Latest job per model",
            ]
        )
        self.cmb_view.currentIndexChanged.connect(self._on_view_changed)
        hb.addWidget(self.cmb_view)

        # Info label to emphasize current-benchmark-only behavior
        info_lbl = QLabel("History is shown for the current benchmark only.")
        hb.addWidget(info_lbl)
        hb.addStretch(1)

        # Download link for last run (her feature)
        self.download_link = RunDownloadLink(self)
        self.download_link.setVisible(False)
        right_l.addWidget(self.download_link)

        # Progress + metrics
        self.progress_panel = ProgressPanel()
        self.metrics_table = MetricsTable(self.state)
        self.metrics_table.set_filter_mode("current")
        self.metrics_table.set_current_benchmark(getattr(self.state, "benchmark_id", None))

        right_l.addWidget(self.progress_panel)
        right_l.addWidget(filter_bar)
        right_l.addWidget(self.metrics_table)

        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)

        self.image_process_requested.connect(self._process_image_hook)

    # ------------------------- domain + view -------------------------

    @pyqtSlot(int)
    def _on_domain_change(self, idx: int) -> None:
        self.state.domain = ["P1", "P2", "P3", "P4"][idx]
        self.benchmark_picker.on_domain_changed()
        # When domain changes, benchmark will be re-selected; clear table scope until then
        self.metrics_table.set_current_benchmark(None)
        self._refresh_metrics_view()

    def _on_view_changed(self, _idx: int) -> None:
        self._refresh_metrics_view()

    # ------------------------- dialogs -------------------------

    def _on_open_image_processing(self) -> None:
        dlg = ImageProcessingDialog(parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            algo = dlg.selected_algorithm()
            self.image_process_requested.emit(algo)

    def _on_open_settings(self) -> None:
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QDialogButtonBox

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
            self.progress_panel.on_log(
                f"Image processing: {self.state.image_processing_algorithm or 'None'}"
            )
        except Exception:
            pass

    # ------------------------- run lifecycle -------------------------

    def _require_ready(self) -> bool:
        if not self.state.model_file:
            QMessageBox.warning(self, "Error", "Please upload a model first.")
            return False
        if not self.state.benchmark_yaml:
            QMessageBox.warning(
                self,
                "Missing benchmark",
                "Select and load a Benchmark before running.",
            )
            return False
        return True

    def _maybe_update_model_signature(self) -> None:
        path = getattr(self.state, "model_file", None)
        self.state.model_signature = _sha256_file(path) if path else None

    # --- optional: model registration hook (no behavioral change if fails) ---

    def _ensure_model_registered(self) -> Optional[str]:
        """
        Optional: ensure current model is registered in DB and return model_id.

        Safe no-op if registry classes are unavailable.
        """
        weights_path = getattr(self.state, "model_file", None)
        fmt_raw = getattr(self.state, "model_format", None) or ""
        if hasattr(fmt_raw, "value"):
            fmt_str = str(fmt_raw.value).lower()
        else:
            fmt_str = str(fmt_raw).lower() if fmt_raw else ""
        if not weights_path or not fmt_str:
            return None

        arch_name = (
            getattr(self.state, "model_arch", None)
            or Path(weights_path).stem
            if weights_path
            else None
        )

        try:
            # Lazy imports to avoid hard coupling if not present
            from agvision.core.db.client import DBClient
            from agvision.core.registry.models import ModelRegistry
            from agvision.core.enums import ModelFormat, TaskType, Domain

            db = DBClient()
            reg = ModelRegistry(db)

            # Task
            try:
                task_raw = getattr(self.state, "taskType", None) or "detection"
                if hasattr(task_raw, "value"):
                    task_str = task_raw.value
                else:
                    task_str = str(task_raw).lower()
                task_val = TaskType(task_str)
            except Exception:
                task_val = TaskType.detection

            # Domain
            try:
                dom_map = {
                    "P1": "weed",
                    "P2": "plant_disease",
                    "P3": "fruit",
                    "P4": "uav",
                }
                domain_val = Domain(dom_map.get(self.state.domain, "plant_disease"))
            except Exception:
                from agvision.core.enums import Domain as DomainEnumFallback
                domain_val = DomainEnumFallback.plant_disease

            fmt_enum = fmt_str if hasattr(fmt_str, "value") else ModelFormat(fmt_str)

            model_id = reg.ensure_registered(
                name=arch_name or Path(weights_path).stem,
                format=fmt_enum,
                task=task_val,
                domain=domain_val,
                weights_path=Path(weights_path),
                extra_metadata={"source": "ui.run_click"},
            )
            return model_id
        except Exception:
            # Completely safe to ignore
            return None

    # --- build params for Eval/API worker ---

    def _build_eval_params(
        self, image_outputs: Optional[list[str]] = None
    ) -> tuple[dict, dict]:
        """
        Build (auto_model, overrides) for worker based on AppState and optional preproc outputs.
        """
        # Format normalize
        fmt_raw = self.state.model_format or ""
        if hasattr(fmt_raw, "value"):
            fmt = str(fmt_raw.value).strip().lower()
        else:
            fmt = str(fmt_raw).strip().lower()
        if fmt in (".onnx",):
            fmt = "onnx"

        auto_model = {
            "format": fmt or "onnx",
            "path": self.state.model_file,
            "imgsz": int(getattr(self.state, "imgsz", 640) or 640),
            "arch": (self.state.model_arch or None), 

        }

        dom_map = {
            "P1": "weed",
            "P2": "plant_disease",
            "P3": "fruit",
            "P4": "uav",
        }
        dom = dom_map.get(self.state.domain, "plant_disease")

        dev = (self.state.device or "Auto").strip().lower()
        dev = "auto" if dev == "auto" else ("cpu" if dev == "cpu" else "gpu")

        overrides: Dict[str, Any] = {
            "domain": dom,
            "eval": {
                "device": dev,
                "batch_size": int(self.state.batch_size or 2),
            },
        }

        if image_outputs:
            overrides["image_processing"] = {"outputs": list(image_outputs)}

        # Inject model_id / benchmark_id if registration works
        model_id = self._ensure_model_registered()
        if model_id:
            overrides.setdefault("model", {})
            overrides["model"]["id"] = model_id
            if getattr(self.state, "benchmark_id", None):
                overrides.setdefault("benchmark", {})
                overrides["benchmark"]["id"] = str(self.state.benchmark_id)
            try:
                self.progress_panel.on_log(
                    f"[UI] Model ensured in DB (id: {model_id})"
                )
            except Exception:
                pass
        else:
            try:
                self.progress_panel.on_log(
                    "[UI] Warning: model_id missing; job may not be saved to DB."
                )
            except Exception:
                pass

        return auto_model, overrides

    # --- start workers ---

    def _start_eval_worker(self, image_outputs: Optional[list[str]] = None) -> None:
        """
        Start evaluation worker with API+local fallback (via create_worker),
        using current benchmark YAML and built overrides.
        """
        if not self.state.benchmark_yaml:
            raise ValueError("benchmark_yaml is required")

        self.cancel = CancelToken()
        auto_model, overrides = self._build_eval_params(image_outputs=image_outputs)

        # Use unified API/local gateway
        self.progress_panel.on_log(
            "Starting evaluation (API with local fallback)..."
        )

        self.worker = create_worker(
            benchmark_yaml=str(self.state.benchmark_yaml),
            auto_model=auto_model,
            overrides=overrides,
            cancel_token=self.cancel,
            force_local=self._is_local_mode_forced(),
        )

        self.signals = self.worker.signals
        self.signals.progress.connect(self.progress_panel.on_progress)
        self.signals.message.connect(self.progress_panel.on_log)
        self.signals.error.connect(self.progress_panel.on_log)
        self.signals.result.connect(self._on_worker_result)
        self.signals.finished.connect(self._on_finished)

        self.thread_pool.start(self.worker)

        self.run_controls.set_running(True)
        self.metrics_table.set_current_benchmark(
            getattr(self.state, "benchmark_id", None)
        )
        self.metrics_table.set_filter_mode("current")

    def _on_run(self) -> None:
        # Ensure columns from YAML before run
        self.metrics_table.refresh_metric_keys_from_state()
        self.metrics_table.set_task_type(
            getattr(self.state, "taskType", None) or "Detection"
        )

        if not self._require_ready():
            return
        if self.worker is not None or self._preproc_worker is not None:
            QMessageBox.information(
                self,
                "Run in progress",
                "A run is already active.",
            )
            return

        self._maybe_update_model_signature()
        self.progress_panel.reset()

        # If image processing is selected → run preproc first
        if self.state.image_processing_algorithm:
            preproc_batch = self._build_preproc_batch_for_algorithm()
            if not preproc_batch:
                QMessageBox.warning(
                    self,
                    "No data",
                    "No images available for preprocessing.",
                )
                return
            self._run_preproc_then_eval(preproc_batch)
            return

        # Otherwise: start eval directly
        self._start_eval_worker(image_outputs=None)

    # --- preprocessing chain ---

    def _build_preproc_batch_for_algorithm(self):
        """
        Build batch for preproc worker from selected image paths.
        Safe no-op if get_selected_image_paths is not provided.
        """
        paths = getattr(self, "get_selected_image_paths", lambda: [])()
        if not paths:
            QMessageBox.warning(
                self,
                "No images",
                "No selected image paths available for preprocessing.",
            )
            return []
        batch = []
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                continue
            batch.append(
                {
                    "id": os.path.basename(p),
                    "image": img,
                    "meta": {"src": p},
                }
            )
        return batch

    def _run_preproc_then_eval(self, preproc_batch: List[Dict[str, Any]]) -> None:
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
            throttle_ms=50,
        )
        self._preproc_worker.signals.progress.connect(
            self.progress_panel.on_progress
        )
        self._preproc_worker.signals.finished.connect(self._on_preproc_finished)
        self._preproc_worker.signals.error.connect(self._on_preproc_error)

        self.thread_pool.start(self._preproc_worker)

    def _on_preproc_error(self, tb_or_msg):
        QMessageBox.critical(self, "Preprocessing error", str(tb_or_msg))
        self.run_controls.set_running(False)
        self._cleanup_preproc()

    def _on_preproc_finished(self, preproc_result: Dict[str, Any]):
        """
        Extract output paths from preproc result and run evaluation on them.
        """
        try:
            items = preproc_result.get("items", []) or []
        except Exception:
            items = []
        output_paths: list[str] = []

        for it in items:
            if it.get("output_path"):
                output_paths.append(it["output_path"])
                continue
            img = it.get("output_image")
            if img is not None:
                import tempfile
                import uuid

                out_dir = os.path.join(
                    tempfile.gettempdir(),
                    f"preproc_run_{uuid.uuid4().hex}",
                )
                os.makedirs(out_dir, exist_ok=True)
                safe_id = "".join(
                    c
                    for c in (it.get("id", "img"))
                    if c.isalnum() or c in ("_", "-")
                )[:64]
                out_path = os.path.join(out_dir, f"{safe_id}.png")
                cv2.imwrite(out_path, img)
                output_paths.append(out_path)

        self._cleanup_preproc()
        self._start_eval_worker(image_outputs=output_paths)

    def _cleanup_preproc(self):
        try:
            if self._preproc_worker is not None:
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

    # --- stop ---

    def _on_stop(self) -> None:
        if self._preproc_cancel_event is not None:
            try:
                self._preproc_cancel_event.set()
                self.progress_panel.on_log(
                    "⏹ Preprocessing stop requested…"
                )
            except Exception:
                pass
        if self.worker is not None:
            self.cancel.set()
            self.progress_panel.on_log(
                "⏹ Evaluation stop requested…"
            )

    # ------------------------- results & history -------------------------

    def _on_worker_result(self, payload: Dict[str, Any]) -> None:
        """
        Handle final metrics from worker and add a row to MetricsTable.
        """
        try:
            task = str(
                payload.get("task")
                or getattr(self.state, "taskType", None)
                or "Segmentation"
            )

            raw_metrics = dict(payload.get("metrics", {}) or {})
            artifacts = dict(payload.get("artifacts", {}) or {})

            self.metrics_table.set_task_type(task)
            metrics_for_table = _normalize_metrics_for_table(
                task, raw_metrics, artifacts
            )

            # Meta priority: from payload.meta, then from state
            meta = dict(payload.get("meta") or {})

            if not meta:
                fmt_display = self.state.model_format or "?"
                if hasattr(fmt_display, "value"):
                    fmt_display = fmt_display.value
                meta = {
                    "model": getattr(self.state, "model_name", None)
                    or getattr(self.state, "model_file", None)
                    or "?",
                    "format": fmt_display,
                    "arch": getattr(self.state, "model_arch", None) or "?",
                }

            self.metrics_table.append_result(
                meta,
                metrics_for_table,
                getattr(self.state, "benchmark_id", None),
            )

            self._refresh_metrics_view()

        except Exception as e:
            self.progress_panel.on_log(
                f"[UI] Result handling error: {e}"
            )

    def _on_finished(self, result: Dict[str, Any]) -> None:
        """
        End-of-run cleanup and activate one-click download link (if info exists).
        """
        self.run_controls.set_running(False)
        self.worker = None
        self.signals = None
        self.progress_panel.on_log("✅ Completed.")

        # Arm download link using run_id / run_dir if provided
        try:
            run_id = (result or {}).get("run_id") or getattr(
                self.state, "run_id", None
            )
            run_dir = (result or {}).get("run_dir") or getattr(
                self.state, "run_dir", None
            )
            if run_id and run_dir:
                from pathlib import Path

                self.download_link.show_for_run(str(run_id), Path(str(run_dir)))
                self.download_link.setVisible(True)
            else:
                self.progress_panel.on_log(
                    "[UI] Download link not armed: missing run_id/run_dir"
                )
        except Exception as e:
            self.progress_panel.on_log(
                f"[UI] Failed to arm download link: {e}"
            )

    # ------------------------- history view (current benchmark only) -------------------------

    def _resolve_db_model_id(self) -> Optional[str]:
        """
        Try to resolve current model_id via RunnerAPI facade.
        Safe failure: returns None if not found or on error.
        """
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

    def _refresh_metrics_view(self) -> None:
        """
        Reload jobs history into MetricsTable according to current view,
        ALWAYS scoped to the current benchmark.
        """
        benchmark_id = getattr(self.state, "benchmark_id", None)
        self.metrics_table.set_current_benchmark(benchmark_id)

        if not benchmark_id:
            return

        try:
            runner: RunnerAPI = self.state.runner  # type: ignore
            view_idx = self.cmb_view.currentIndex()

            rows: List[Dict[str, Any]] = []

            if view_idx == 0:
                # All jobs of selected model (for this benchmark)
                model_id = self._resolve_db_model_id()
                if model_id:
                    rows = runner.list_jobs(
                        model_id=model_id,
                        benchmark_id=benchmark_id,
                    )
                else:
                    # If no model resolved, show all jobs for this benchmark
                    rows = runner.list_jobs(benchmark_id=benchmark_id)

            else:
                # Latest job per model (for this benchmark)
                rows = runner.list_latest_job_per_model_for_benchmark(
                    benchmark_id
                )

            normalized: List[Dict[str, Any]] = []
            for r in rows:
                duration = _seconds_between(
                    r.get("started_at"),
                    r.get("completed_at"),
                )
                meta = {
                    "date": _format_job_time(
                        r.get("completed_at")
                        or r.get("started_at")
                        or r.get("created_at")
                    ),
                    "model": (
                        r.get("model_name")
                        or r.get("model_label")
                        or r.get("model")
                        or r.get("model_path")
                        or r.get("model_id", "?")
                    ),
                    "format": r.get("model_format")
                    or r.get("format")
                    or "?",
                    "arch": r.get("model_arch") or r.get("arch") or "?",
                    "duration": duration if duration is not None else "-",
                }
                metrics = r.get("metrics", {}) or {}
                normalized.append(
                    {
                        "meta": meta,
                        "metrics": metrics,
                        "benchmark": str(benchmark_id),
                    }
                )

            self.metrics_table.replace_with_history(normalized)

            visible_rows = len(self.metrics_table._filtered_rows())
            self.progress_panel.on_log(
                f"[UI] history (jobs) loaded: {len(normalized)} rows "
                f"(bench: {benchmark_id}); visible: {visible_rows}"
            )

            # Force current-benchmark scope
            self.metrics_table.set_filter_mode("current")

        except Exception as e:
            try:
                self.progress_panel.on_log(
                    f"[UI] history load error: {e}"
                )
            except Exception:
                pass

    # ------------------------- misc -------------------------

    def _is_local_mode_forced(self) -> bool:
        """Check if local-only mode is explicitly forced via env."""
        env_setting = os.getenv("AGVISION_USE_API", "auto").lower()
        return env_setting in ("false", "0", "no", "local")

    def _get_server_url(self) -> str:
        """Get server URL from configuration."""
        return os.getenv("AGVISION_SERVER_URL", "http://localhost:8000")
