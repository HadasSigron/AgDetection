from __future__ import annotations
from typing import Dict, Any, List, Literal, Optional
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem

from ui.state.app_state import AppState

FilterMode = Literal["current", "all"]


class MetricsTable(QWidget):
    """
    Compact results table (rows = runs, columns = meta + metric values).
    The metric columns can be changed dynamically (per task or per benchmark).
    We store ALL past results in memory and filter by 'current benchmark' if needed.
    """
    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state

        # In-memory store of all rows:
        # { "benchmark": str|None, "meta": {...}, "metrics": {<display_key>: value} }
        self._all_results: List[Dict[str, Any]] = []

        # Filtering
        self._filter_mode: FilterMode = "current"
        self._current_benchmark_id: Optional[str] = None

        # Current column schema (left meta + right metric display keys)
        self._meta_cols = ["Model", "Format", "Arch", "Run time"]
        self._metric_cols: List[str] = ["mIoU", "Pixel Accuracy"]  # safe default for segmentation

        self._build()

    # ---------------- UI ----------------

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        title = QLabel("Results")
        title.setStyleSheet("font-weight:600")
        layout.addWidget(title)

        self.columns = self._meta_cols + self._metric_cols
        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        layout.addWidget(self.table)

    # ------------- Public API -------------

    def set_current_benchmark(self, benchmark_id: Optional[str]) -> None:
        self._current_benchmark_id = benchmark_id
        self._refresh_view()

    def set_filter_mode(self, mode: FilterMode) -> None:
        if mode not in ("current", "all"):
            return
        self._filter_mode = mode
        self._refresh_view()

    def set_task_type(self, task_type: str) -> None:
        """
        Keeps for compatibility; the actual metric columns are supplied
        via set_metric_columns(...) when a run finishes.
        """
        # no-op here; columns are controlled by set_metric_columns()
        return

    def set_metric_columns(self, display_metric_keys: List[str]) -> None:
        """
        Replace the right-side metric columns with the provided display keys.
        Example: ["mIoU", "Pixel Accuracy"] or ["mAP@0.5", "mAP@0.5:0.95"].
        """
        self._metric_cols = list(display_metric_keys or [])
        self.columns = self._meta_cols + self._metric_cols
        self.table.setColumnCount(len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self._refresh_view()

    def append_result(self, meta: Dict[str, Any], metrics_display: Dict[str, Any], benchmark_id: Optional[str]) -> None:
        """
        Append a single run.
        'metrics_display' must already use display keys matching self._metric_cols.
        """
        record = {
            "benchmark": benchmark_id,
            "meta": {
                "model": meta.get("model", "?"),
                "format": meta.get("format", "?"),
                "arch": meta.get("arch", "?"),
                "duration": meta.get("duration", "-"),
            },
            "metrics": dict(metrics_display or {}),
        }
        self._all_results.append(record)
        self._refresh_view()

    # ------------- internals -------------

    def _filtered_results(self) -> List[Dict[str, Any]]:
        if self._filter_mode == "all":
            return list(self._all_results)
        if not self._current_benchmark_id:
            return []
        return [r for r in self._all_results if r.get("benchmark") == self._current_benchmark_id]

    def _refresh_view(self) -> None:
        rows = self._filtered_results()
        self.table.setRowCount(0)

        for rec in rows:
            meta = rec["meta"]
            mdisp = rec["metrics"]  # already using display keys

            row = self.table.rowCount()
            self.table.insertRow(row)

            # meta values (fixed order)
            values = [
                meta.get("model", "?"),
                meta.get("format", "?"),
                meta.get("arch", "?"),
                meta.get("duration", "-"),
            ]

            # metric values in the *current* header order
            values.extend([str(mdisp.get(col, "-")) for col in self._metric_cols])

            for col, val in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(str(val)))
