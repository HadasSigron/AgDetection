from __future__ import annotations
from typing import Dict, Any, List, Literal, Optional
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem

from ui.state.app_state import AppState

# Default metric columns per task type; can later be driven by configs/metrics.defaults.yaml
METRIC_COLUMNS_BY_TASK = {
    "Detection": ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "Latency (ms/img)", "Params (M)"],
    "Classification": ["Accuracy", "F1 (macro)", "Precision (macro)", "Recall (macro)", "Latency (ms/img)", "Params (M)"],
    "Segmentation": ["mIoU", "Dice/F1", "Precision", "Recall", "Latency (ms/img)", "Params (M)"],
}

FilterMode = Literal["current", "all"]


class MetricsTable(QWidget):
    """
    Results table for runs (rows) × metrics (columns), with fixed meta columns to the left.
    - Benchmark column was removed per requirement.
    - Table stores ALL runs in-memory and can filter to show only the current benchmark's runs.
    """
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state

        # Internal store of ALL results ever appended during the session.
        # Each item: {"benchmark": str, "meta": dict, "metrics": dict}
        self._all_results: List[Dict[str, Any]] = []

        # Filtering state
        self._filter_mode: FilterMode = "current"
        self._current_benchmark_id: Optional[str] = None

        self._build()

    def _build(self):
        layout = QVBoxLayout(self)
        title = QLabel("Results")
        title.setStyleSheet("font-weight:600")
        layout.addWidget(title)

        # Compose columns: meta + metrics (based on chosen task).
        # NOTE: Benchmark column intentionally removed.
        meta_cols = ["Model", "Format", "Arch", "Run time"]
        metrics = METRIC_COLUMNS_BY_TASK.get(self.state.taskType or "Detection", METRIC_COLUMNS_BY_TASK["Detection"])
        self.columns = meta_cols + metrics

        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        layout.addWidget(self.table)

    # ---------- Public API ----------

    def set_current_benchmark(self, benchmark_id: Optional[str]) -> None:
        """Set the 'current' benchmark for filtering; call on tab/domain/benchmark change."""
        self._current_benchmark_id = benchmark_id
        self._refresh_view()

    def set_filter_mode(self, mode: FilterMode) -> None:
        """Choose between 'current' (only current benchmark) and 'all' (all history)."""
        if mode not in ("current", "all"):
            return
        self._filter_mode = mode
        self._refresh_view()

    def append_result(self, meta: Dict[str, Any], metrics: Dict[str, Any], benchmark_id: Optional[str]) -> None:
        """
        Append a single run result to the internal store and refresh the table based on current filter.
        `benchmark_id` is stored internally for filtering; it is NOT shown as a table column.
        """
        record = {
            "benchmark": benchmark_id,
            "meta": {
                # Ensure all expected meta keys exist; 'benchmark' no longer displayed.
                "model": meta.get("model", "?"),
                "format": meta.get("format", "?"),
                "arch": meta.get("arch", "?"),
            },
            "metrics": dict(metrics or {}),
        }
        self._all_results.append(record)
        self._refresh_view()

    # ---------- Internal helpers ----------

    def _filtered_results(self) -> List[Dict[str, Any]]:
        if self._filter_mode == "all":
            return list(self._all_results)
        # 'current' mode
        if not self._current_benchmark_id:
            # If no benchmark selected yet, show nothing in 'current' mode.
            return []
        return [r for r in self._all_results if r.get("benchmark") == self._current_benchmark_id]

    def _refresh_view(self) -> None:
        # Clear and repopulate table according to current filter.
        rows = self._filtered_results()
        self.table.setRowCount(0)

        for rec in rows:
            meta = rec["meta"]
            metrics = rec["metrics"]

            row = self.table.rowCount()
            self.table.insertRow(row)

            # Fixed meta columns (no benchmark column)
            values = [
                meta.get("model", "?"),
                meta.get("format", "?"),
                meta.get("arch", "?"),
                metrics.get("duration", "-"),  # run time lives under metrics for MVP
            ]
            metric_keys = [c for c in self.columns if c not in ("Model", "Format", "Arch", "Run time")]
            values.extend([str(metrics.get(k, "-")) for k in metric_keys])

            for col, val in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(str(val)))
                
    def set_task_type(self, task_type: str) -> None:
        """Recompute metric columns by task and refresh the header + view."""
        meta_cols = ["Model", "Format", "Arch", "Run time"]
        metrics = METRIC_COLUMNS_BY_TASK.get(task_type or "Detection",
                                            METRIC_COLUMNS_BY_TASK["Detection"])
        self.columns = meta_cols + metrics
        self.table.setColumnCount(len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self._refresh_view()  # make sure your table has this; if לא, עדכני את ציור השורות הקיימות
