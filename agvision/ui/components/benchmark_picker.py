# # ui/components/benchmark_picker.py
# from __future__ import annotations

# import json
# import logging
# import yaml
# from pathlib import Path
# from typing import Any, Dict, Optional

# from PyQt6.QtWidgets import (
#     QWidget, QVBoxLayout, QLabel,
#     QPushButton, QTextEdit, QComboBox
# )

# from core.config.schema import TaskType, Domain
# from core.db.client import DBClient
# from core.registry.benchmarks import BenchmarkStore
# from ui.state.app_state import AppState

# logger = logging.getLogger(__name__)


# class BenchmarkPicker(QWidget):
#     """Benchmark selection panel with DB-backed storage."""
#     def __init__(self, state: AppState, parent: QWidget | None = None):
#         super().__init__(parent)
#         self.state = state
        
#         # Initialize DB store
#         try:
#             db_client = DBClient()
#             self.store = BenchmarkStore(db_client)
#         except Exception as e:
#             logger.error(f"Failed to connect to database: {e}")
#             self.store = None
            
#         self._build()
#         self._update_benchmark_list()

#     def _build(self) -> None:
#         """Build the UI components."""
#         self.setObjectName("panel")
#         self.setStyleSheet("#panel{border:1px solid #ccc;border-radius:8px;padding:10px}")
#         layout = QVBoxLayout(self)

#         title = QLabel("Benchmark")
#         title.setStyleSheet("font-weight:600")
#         layout.addWidget(title)

#         # Benchmark dropdown
#         self.cmb_benchmarks = QComboBox()
#         self.cmb_benchmarks.setPlaceholderText("Select a benchmark...")
#         self.cmb_benchmarks.currentIndexChanged.connect(self._on_selection_changed)
#         layout.addWidget(self.cmb_benchmarks)

#         # Import button for YAML migration
#         btn_import = QPushButton("Import from YAML...")
#         btn_import.clicked.connect(self._import_yaml)
#         layout.addWidget(btn_import)

#         # Summary display
#         self.txt_summary = QTextEdit()
#         self.txt_summary.setReadOnly(True)
#         self.txt_summary.setPlaceholderText(
#             "Select a benchmark to view details..." if self.store else
#             "Database connection failed. Please check configuration."
#         )
#         layout.addWidget(self.txt_summary)

#     def on_domain_changed(self) -> None:
#         """Update benchmark list when domain changes."""
#         logger.info(f"Domain changed to: {self.state.domain}")
#         self.txt_summary.clear()
#         self.state.benchmark_id = None
#         self.state.benchmark_yaml = None
#         self.state.benchmark_summary.clear()
#         self._update_benchmark_list()

#     def _update_benchmark_list(self) -> None:
#         """Update benchmark dropdown with filtered benchmarks from DB."""
#         if not self.store:
#             return
            
#         try:
#             # Get current domain
#             domain_str = (self.state.domain or "P1")
#             domain_map = {
#                 "P1": "weed",
#                 "P2": "plant_disease",
#                 "P3": "fruit",
#                 "P4": "uav"
#             }
#             domain = Domain(domain_map[domain_str])
                
#             # Load benchmarks - convert from UI TaskType ("Detection") to DB task_type ("detection")
#             task_str = str(self.state.taskType or "").lower() if self.state.taskType else None
#             if task_str:
#                 task = TaskType(task_str)
#             else:
#                 task = None
                
#             # Load benchmarks from DB
#             benchmarks = self.store.list_benchmarks(domain=domain, task=task)
            
#             # Update dropdown
#             self.cmb_benchmarks.clear()
#             self.cmb_benchmarks.addItem("Select a benchmark...", None)
            
#             for benchmark in benchmarks:
#                 display_name = f"{benchmark['name']} ({benchmark['task']})"
#                 self.cmb_benchmarks.addItem(display_name, benchmark['id'])
                
#         except Exception as e:
#             logger.error(f"Failed to load benchmarks: {e}")
#             self.txt_summary.setPlainText(f"Error loading benchmarks: {e}")

#     def _on_selection_changed(self, index: int) -> None:
#         """Handle benchmark selection from dropdown."""
#         if index <= 0 or not self.store:  # Skip placeholder item
#             self.txt_summary.clear()
#             self.state.benchmark_id = None
#             self.state.benchmark_summary.clear()
#             return
            
#         benchmark_id = self.cmb_benchmarks.currentData()
#         try:
#             # Get benchmark from DB
#             benchmark = self.store.get_benchmark(benchmark_id)
#             if not benchmark:
#                 raise ValueError(f"Benchmark not found: {benchmark_id}")
                
#             # Update state
#             self.state.benchmark_id = benchmark_id
#             self.state.benchmark_summary = benchmark
            
#             # Get path to YAML file from DB and update state
#             yaml_path = benchmark.get("path")
#             if not yaml_path:
#                 raise ValueError(f"No YAML path found for benchmark {benchmark_id}")
                
#             self.state.benchmark_yaml = yaml_path
#             logger.info(f"Loaded YAML from path: {yaml_path}")
            
#             # Load and parse YAML for display
#             with open(yaml_path) as f:
#                 data = yaml.safe_load(f)
                
#             # Format summary for display
#             dataset_config = data.get("dataset", {})
#             eval_config = data.get("eval", {})
            
#             summary = [
#                 f"Name: {benchmark["name"]}",
#                 f"Task: {benchmark["task"]}",
#                 f"Domain: {benchmark["domain"]}",
#                 f"\nDataset Configuration:",
#                 json.dumps(dataset_config, indent=2)
#             ]
            
#             if eval_config:
#                 summary.extend([
#                     f"\nEvaluation Configuration:",
#                     json.dumps(eval_config, indent=2)
#                 ])
                
#             self.txt_summary.setPlainText("\n".join(summary))
            
#         except Exception as e:
#             logger.error(f"Failed to load benchmark {benchmark_id}: {e}")
#             self.txt_summary.setPlainText(f"Error loading benchmark: {e}")

#     def _import_yaml(self) -> None:
#         """Import benchmarks from YAML files."""
#         if not self.store:
#             error_msg = "[Import] Cannot import benchmarks: database connection not available"
#             logger.error(error_msg)
#             self.txt_summary.setPlainText(error_msg)
#             return
            
#         try:
#             # Get current domain and its corresponding directory
#             domain = self.state.domain or Domain.weed
#             domain_dir = DOMAIN_DIRS.get(domain, "detection")
#             yaml_dir = Path(f"configs/benchmarks/{domain_dir}")
            
#             if not yaml_dir.exists():
#                 error_msg = f"[Import] Cannot import benchmarks from '{domain.name}': directory {yaml_dir} not found"
#                 logger.error(error_msg)
#                 self.txt_summary.setPlainText(error_msg)
#                 return
                
#             # Migrate YAML files and get benchmark details
#             benchmark_ids = self.store.migrate_yaml_directory(yaml_dir)
            
#             # Get benchmark details from YAML
#             benchmark_details = []
#             for benchmark_id in benchmark_ids:
#                 info = self.store.get_benchmark(benchmark_id)
#                 if info:
#                     details = [
#                         f"YAML: {info.yaml_path}",
#                         f"Task: {info.task}",
#                         f"Images: {info.images_path}",
#                     ]
#                     if info.masks_path:
#                         details.append(f"Masks/Annotations: {info.masks_path}")
#                     benchmark_details.extend(details)
            
#             # Update UI
#             self._update_benchmark_list()
            
#             # Log success
#             logger.info(f"[Import] Successfully imported {len(benchmark_ids)} benchmark(s)")
            
#             # Update UI text with benchmark details in the same format as shown
#             self.txt_summary.setPlainText("\n".join(benchmark_details))
            
#         except Exception as e:
#             error_msg = f"Failed to import benchmarks: {e}"
#             logger.error(error_msg)
#             self.txt_summary.setPlainText(error_msg)

# ui/components/benchmark_picker.py
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel,
    QPushButton, QTextEdit, QComboBox
)

from core.config.schema import TaskType, Domain
from core.db.client import DBClient
from core.registry.benchmarks import BenchmarkStore
from ui.state.app_state import AppState

logger = logging.getLogger(__name__)


def _normalize_domain(domain_val: Any) -> Optional[Domain]:
    if domain_val is None:
        return None
    if isinstance(domain_val, Domain):
        return domain_val
    if isinstance(domain_val, str):
        s = domain_val.strip()
        p_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
        if s in p_map:
            return Domain(p_map[s])
        try:
            return Domain(s.lower())
        except Exception:
            logger.warning(f"Unknown domain string: {domain_val!r}")
            return None
    logger.warning(f"Unsupported domain type: {type(domain_val)}")
    return None


def _normalize_task(task_val: Any) -> Optional[TaskType]:
    if task_val is None:
        return None
    if isinstance(task_val, TaskType):
        return task_val
    if isinstance(task_val, str):
        s = task_val.strip().lower()
        try:
            return TaskType(s)
        except Exception:
            logger.warning(f"Unknown task string: {task_val!r}")
            return None
    logger.warning(f"Unsupported task type: {type(task_val)}")
    return None


def _task_to_dir(task: Optional[TaskType | str]) -> str:
    """
    החזרה של שם התיקייה תחת configs/benchmarks/<dir>
    בצורת מחרוזת ('detection'/'segmentation'/'classification').
    חסין לשמות members (upper/lower) ולמקרים של str.
    """
    if isinstance(task, TaskType):
        # העדף value; אם אין—קח name ב־lower
        return getattr(task, "value", None) or getattr(task, "name", "detection").lower()
    if isinstance(task, str) and task:
        return task.strip().lower()
    return "detection"


class BenchmarkPicker(QWidget):
    """Benchmark selection panel with DB-backed storage."""
    def __init__(self, state: AppState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state

        try:
            db_client = DBClient()
            self.store: Optional[BenchmarkStore] = BenchmarkStore(db_client)
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            self.store = None

        self._build()
        self._update_benchmark_list()

    def _build(self) -> None:
        self.setObjectName("panel")
        self.setStyleSheet("#panel{border:1px solid #ccc;border-radius:8px;padding:10px}")
        layout = QVBoxLayout(self)

        title = QLabel("Benchmark")
        title.setStyleSheet("font-weight:600")
        layout.addWidget(title)

        self.cmb_benchmarks = QComboBox()
        self.cmb_benchmarks.setPlaceholderText("Select a benchmark...")
        self.cmb_benchmarks.currentIndexChanged.connect(self._on_selection_changed)
        layout.addWidget(self.cmb_benchmarks)

        self.btn_import = QPushButton("Import from YAML...")
        self.btn_import.clicked.connect(self._import_yaml)
        layout.addWidget(self.btn_import)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setPlaceholderText(
            "Select a benchmark to view details..." if self.store else
            "Database connection failed. Please check configuration."
        )
        layout.addWidget(self.txt_summary)

        if not self.store:
            self.cmb_benchmarks.setEnabled(False)
            self.btn_import.setEnabled(False)

    def on_domain_changed(self) -> None:
        logger.info(f"Domain changed to: {self.state.domain}")
        self.txt_summary.clear()
        self.state.benchmark_id = None
        self.state.benchmark_yaml = None
        if hasattr(self.state, "benchmark_summary") and isinstance(self.state.benchmark_summary, dict):
            self.state.benchmark_summary.clear()
        self._update_benchmark_list()

    def _current_filters(self) -> Tuple[Optional[Domain], Optional[TaskType]]:
        domain = _normalize_domain(getattr(self.state, "domain", None))
        task = _normalize_task(getattr(self.state, "taskType", None))
        return domain, task

    def _update_benchmark_list(self) -> None:
        if not self.store:
            return
        try:
            domain, task = self._current_filters()
            benchmarks = self.store.list_benchmarks(domain=domain, task=task)

            self.cmb_benchmarks.blockSignals(True)
            self.cmb_benchmarks.clear()
            self.cmb_benchmarks.addItem("Select a benchmark...", None)
            for benchmark in benchmarks:
                display_name = f"{benchmark['name']} • {benchmark['domain']} / {benchmark['task']}"
                self.cmb_benchmarks.addItem(display_name, benchmark["id"])
            self.cmb_benchmarks.blockSignals(False)

            self.txt_summary.clear()

        except Exception as e:
            logger.error(f"Failed to load benchmarks: {e}")
            self.txt_summary.setPlainText(f"Error loading benchmarks: {e}")

    def _on_selection_changed(self, index: int) -> None:
        if index <= 0 or not self.store:
            self.txt_summary.clear()
            self.state.benchmark_id = None
            if hasattr(self.state, "benchmark_summary") and isinstance(self.state.benchmark_summary, dict):
                self.state.benchmark_summary.clear()
            return

        benchmark_id = self.cmb_benchmarks.currentData()
        try:
            benchmark = self.store.get_benchmark(benchmark_id)
            if not benchmark:
                raise ValueError(f"Benchmark not found: {benchmark_id}")

            self.state.benchmark_id = benchmark_id
            self.state.benchmark_summary = benchmark

            yaml_path = benchmark.get("path")
            if not yaml_path:
                raise ValueError(f"No YAML path found for benchmark {benchmark_id}")

            self.state.benchmark_yaml = yaml_path
            logger.info(f"Loaded YAML from path: {yaml_path}")

            dataset_config: Dict[str, Any] = {}
            eval_config: Dict[str, Any] = {}

            metadata = benchmark.get("metadata") or {}
            if isinstance(metadata, dict):
                dataset_config = metadata.get("dataset", {}) or {}
                eval_config = metadata.get("eval", {}) or {}

            if not dataset_config or not eval_config:
                try:
                    with open(yaml_path, "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f) or {}
                    dataset_config = dataset_config or data.get("dataset", {}) or {}
                    eval_config = eval_config or data.get("eval", {}) or {}
                except Exception as yf:
                    logger.warning(f"Unable to read YAML file {yaml_path}: {yf}")

            summary_lines = [
                f"Name: {benchmark['name']}",
                f"Task: {benchmark['task']}",
                f"Domain: {benchmark['domain']}",
                "\nDataset Configuration:",
                json.dumps(dataset_config, indent=2, ensure_ascii=False),
            ]
            if eval_config:
                summary_lines += [
                    "\nEvaluation Configuration:",
                    json.dumps(eval_config, indent=2, ensure_ascii=False),
                ]
            self.txt_summary.setPlainText("\n".join(summary_lines))

        except Exception as e:
            logger.error(f"Failed to load benchmark {benchmark_id}: {e}")
            self.txt_summary.setPlainText(f"Error loading benchmark: {e}")

    def _import_yaml(self) -> None:
        if not self.store:
            msg = "[Import] Cannot import benchmarks: database connection not available"
            logger.error(msg)
            self.txt_summary.setPlainText(msg)
            return

        try:
            _, task = self._current_filters()
            task_dir = _task_to_dir(task)  # ← כאן היה הבאג; עכשיו חסין ל-Enum בשמות שונים
            yaml_dir = Path(f"configs/benchmarks/{task_dir}")

            if not yaml_dir.exists():
                msg = f"[Import] Cannot import benchmarks: directory {yaml_dir} not found"
                logger.error(msg)
                self.txt_summary.setPlainText(msg)
                return

            benchmark_ids = self.store.migrate_yaml_directory(yaml_dir)

            details: list[str] = []
            for bid in benchmark_ids:
                info = self.store.get_benchmark(bid)
                if info:
                    details.extend([
                        f"YAML: {info.get('path')}",
                        f"Task: {info.get('task')}",
                        f"Domain: {info.get('domain')}",
                        "",
                    ])

            self._update_benchmark_list()
            logger.info(f"[Import] Successfully imported {len(benchmark_ids)} benchmark(s)")
            self.txt_summary.setPlainText("\n".join(details) if details else "No benchmarks imported.")

        except Exception as e:
            msg = f"Failed to import benchmarks: {e}"
            logger.error(msg)
            self.txt_summary.setPlainText(msg)
