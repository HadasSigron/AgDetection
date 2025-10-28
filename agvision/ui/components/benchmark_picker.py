# ui/components/benchmark_picker.py
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel,
    QPushButton, QTextEdit, QComboBox,QLineEdit
)

from agvision.core.config.schema import TaskType, Domain
from agvision.core.db.client import DBClient
from agvision.core.registry.benchmarks import BenchmarkStore
from agvision.ui.state.app_state import AppState

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


logger = logging.getLogger(__name__)


# ---------- helpers ----------

def _normalize_domain(domain_val: Any) -> Optional[Domain]:
    """Accept UI codes (P1..P4), enum, or plain string → Domain enum or None."""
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
    """Accept UI value/enum/string → TaskType enum or None."""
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
    Map task to the directory name under configs/benchmarks/<task>/<domain>.
    Returns lowercase "detection"/"segmentation"/"classification".
    """
    if isinstance(task, TaskType):
        return getattr(task, "value", None) or getattr(task, "name", "detection").lower()
    if isinstance(task, str) and task:
        return task.strip().lower()
    return "detection"


def _domain_to_dir(domain: Optional[Domain | str]) -> str:
    """Map domain to directory segment under configs/benchmarks/<task>/<domain>."""
    if isinstance(domain, Domain):
        return domain.value
    if isinstance(domain, str) and domain:
        return domain.strip().lower()
    # Default that matches existing repo layout
    return "plant_disease"


# ---------- widget ----------

class BenchmarkPicker(QWidget):
    """Benchmark selection panel with DB-backed storage."""
    def __init__(self, state: AppState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state

        # Try to connect the store once; if it fails we disable the controls.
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

    # ---------- interactions ----------

    def on_domain_changed(self) -> None:
        """Called by the parent when the user switches tabs (P1..P4)."""
        logger.info(f"Domain changed to: {self.state.domain}")
        self.txt_summary.clear()
        self.state.benchmark_id = None
        self.state.benchmark_yaml = None
        if hasattr(self.state, "benchmark_summary") and isinstance(self.state.benchmark_summary, dict):
            self.state.benchmark_summary.clear()
        self._update_benchmark_list()

    def _current_filters(self) -> Tuple[Optional[Domain], Optional[TaskType]]:
        """Resolve current domain/task filters from UI state."""
        domain = _normalize_domain(getattr(self.state, "domain", None))
        task = _normalize_task(getattr(self.state, "taskType", None))
        return domain, task

    def _update_benchmark_list(self) -> None:
        """Reload combobox items from DB according to filters."""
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
        """Load selected benchmark and display dataset/eval summary."""
        if index <= 0 or not self.store:
            self.txt_summary.clear()
            self.state.benchmark_id = None
            if hasattr(self.state, "benchmark_summary") and isinstance(self.state.benchmark_summary, dict):
                try:
                    self.state.benchmark_summary.clear()
                except Exception:
                    pass
            return

        benchmark_id = self.cmb_benchmarks.currentData()
        try:
            benchmark = self.store.get_benchmark(benchmark_id)
            if not benchmark:
                raise ValueError(f"Benchmark not found: {benchmark_id}")

            self.state.benchmark_id = benchmark_id
            self.state.benchmark_summary = dict(benchmark)

            yaml_path = benchmark.get("path")
            if not yaml_path:
                raise ValueError(f"No YAML path found for benchmark {benchmark_id}")

            self.state.benchmark_yaml = yaml_path
            logger.info(f"Loaded YAML from path: {yaml_path}")

            # Prefer DB metadata; fall back to YAML if missing.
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
        """
        Import all YAMLs for the current task+domain directory and show an accurate summary.
        """
        if not self.store:
            msg = "[Import] Cannot import benchmarks: database connection not available"
            logger.error(msg)
            self.txt_summary.setPlainText(msg)
            return

        try:
            domain, task = self._current_filters()
            task_dir = _task_to_dir(task)
            domain_dir = _domain_to_dir(domain)
            yaml_dir = CONFIGS_DIR / "benchmarks" / task_dir / domain_dir

            if not yaml_dir.exists():
                msg = f"[Import] Cannot import benchmarks: directory {yaml_dir} not found"
                logger.error(msg)
                self.txt_summary.setPlainText(msg)
                return

            stats = self.store.migrate_yaml_directory(yaml_dir)
            created = int(stats.get("created", 0))
            updated = int(stats.get("updated", 0))
            skipped = int(stats.get("skipped", 0))
            events = list(stats.get("events", []))

            # If store didn't provide "changed", derive it from counters
            changed = bool(stats.get("changed", (created + updated) > 0))

            # Always refresh the list after import
            self._update_benchmark_list()

            if not changed:
                human = f"✔ Everything is already up to date. Nothing to import (skipped: {skipped})."
                logger.info("[Import] No changes; all benchmarks already exist.")
                self.txt_summary.setPlainText(human)
                return

            # Show concise details for created/updated only
            lines = [
                f"Imported from: {yaml_dir}",
                f"Created: {created}, Updated: {updated}, Unchanged: {skipped}",
                ""
            ]
            for e in events:
                if e.get("action") in ("created", "updated"):
                    lines.append(f"{e['action'].upper()}: {e.get('path')} (id={e.get('id')})")

            logger.info(f"[Import] Done. Created={created}, Updated={updated}, Skipped={skipped}")
            self.txt_summary.setPlainText("\n".join(lines))

        except Exception as e:
            msg = f"Failed to import benchmarks: {e}"
            logger.error(msg)
            self.txt_summary.setPlainText(msg)
