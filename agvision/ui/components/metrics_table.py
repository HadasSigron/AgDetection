from __future__ import annotations
from typing import Any, Dict, List, Optional, Iterable, Literal

# Prefer PyQt6; allow PyQt5 fallback
try:  # pragma: no cover
    from PyQt6.QtWidgets import (
        QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QHeaderView
    )
except Exception:  # pragma: no cover
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QHeaderView
    )

from agvision.ui.state.app_state import AppState

FilterMode = Literal["current", "all"]


try:  # PyQt6 preferred
    from PyQt6.QtCore import Qt, QSettings
except Exception:  # PyQt5 fallback
    from PyQt5.QtCore import Qt, QSettings

# Put this near the top of metrics_table.py (after imports).

try:
    from PyQt6.QtWidgets import QTableWidgetItem
    from PyQt6.QtCore import Qt
except Exception:
    from PyQt5.QtWidgets import QTableWidgetItem
    from PyQt5.QtCore import Qt


class NumberItem(QTableWidgetItem):
    """
    A table item that sorts numerically.
    - Accepts any value; tries to parse float for sorting.
    - Falls back to 0.0 if parsing fails.
    """
    def __init__(self, value: object, text: str = ""):
        if text:
            super().__init__(text)
        else:
            super().__init__(str(value if value is not None else ""))
        self._num = self._to_float(value)

    @staticmethod
    def _to_float(v) -> float:
        try:
            return float(str(v).rstrip("s"))
        except Exception:
            return 0.0

    def __lt__(self, other) -> bool:
        if isinstance(other, NumberItem):
            return self._num < other._num
        # Fallback to text compare if other is not NumberItem
        return super().__lt__(other)



# --- Tooltips dictionary (EN only) ---

HEADER_HELP: dict[str, str] = {
    "Date": "Timestamp the run finished (or started).",
    "Model": "Human-friendly model label (name or file stem).",
    "Format": "Model format: ONNX / TorchScript / registry, etc.",
    "Arch": "Model architecture or family (e.g., YOLOv8, ConvNeXt-T).",
    "Run time": "Total run duration (seconds) or reported runtime.",
    "Combined Score": (
        "Single ranking score computed from normalized metrics with weights "
        "and directions defined in configs/metrics.defaults.yaml. Higher is better."
    ),
}

METRIC_HELP: dict[str, str] = {
    # Classification
    "Accuracy": "Correct predictions / total samples. Range [0,1]. Higher is better.",
    "Precision": "TP / (TP + FP): of the predicted positives, how many are correct. Higher is better.",
    "Recall": "TP / (TP + FN): of the true positives, how many were found. Higher is better.",
    "F1": "Harmonic mean of Precision and Recall: 2*P*R/(P+R). Higher is better.",

    # Detection (AP/mAP)
    "AP@0.5": (
        "Average Precision at IoU=0.5 (area under the precision-recall curve). "
        "Per-class AP averaged if multiple classes. Higher is better."
    ),
    "AP@0.5:0.95": (
        "Average Precision averaged across IoU thresholds [0.50:0.95] step 0.05. "
        "Stricter and more informative; higher is better."
    ),
    "mAP@0.5": (
        "Mean AP at IoU=0.5 across classes (mAP50). Higher is better."
    ),
    "mAP@0.5:0.95": (
        "Mean AP averaged across IoU thresholds [0.50..0.95] (COCO style). Higher is better."
    ),

    # Segmentation
    "mIoU": (
        "Mean Intersection over Union across classes. "
        "IoU = TP / (TP + FP + FN). Higher is better."
    ),
    "Dice": (
        "Dice coefficient (a.k.a. Sørensen–Dice / F1 for masks): "
        "2*TP / (2*TP + FP + FN). Higher is better."
    ),
    "Pixel Accuracy": (
        "Fraction of correctly classified pixels. Higher is better."
    ),

    # Performance
    "Latency": (
        "Average inference time per image (milliseconds). Lower is better."
    ),
    "Run time (s)": (
        "Overall run duration in seconds. Lower is better."
    ),
}

def _tooltip_for_title(title: str) -> str:
    """Return tooltip HTML for a given header title."""
    t = (title or "").strip()
    aliases = {
        "Dice/F1": "Dice",
        "Run time": "Run time (s)",
    }
    key = aliases.get(t, t)
    return METRIC_HELP.get(key, f"<b>{t}</b>")



# ----------------------------- helpers -----------------------------

def _display_name(key: str) -> str:
    """
    Map a raw YAML metric key to a friendly column header.
    Keep canonical uppercase for AP/mAP variants.
    """
    k = (key or "").strip()
    low = k.lower()

    # exact known keys
    mapping = {
        "miou": "mIoU",
        "mean_iou": "mIoU",
        "pixel_accuracy": "Pixel Accuracy",
        "pa": "Pixel Accuracy",
        "dice": "Dice",
        "f1": "F1",
        "f1_score": "F1",
        "precision": "Precision",
        "recall": "Recall",
        "accuracy": "Accuracy",
        "map@0.5": "mAP@0.5",
        "map@0.5:0.95": "mAP@0.5:0.95",
        "map50": "mAP@0.5",
        "map5095": "mAP@0.5:0.95",
        "ap50": "AP@0.5",
        "ap5095": "AP@0.5:0.95",
        "runtime_sec": "Run time (s)",
        "duration": "Run time (s)",
        # add raw “ap@...” as well
        "ap@0.5": "AP@0.5",
        "ap@0.5:0.95": "AP@0.5:0.95",
    }
    if low in mapping:
        return mapping[low]

    # Normalization rules
    if low.startswith("map@") or low.startswith("map"):
        return "m" + k[1:] if k and k[0] in ("m", "M") else f"m{k}"
    if low.startswith("ap@"):
        # force canonical uppercase prefix
        return "AP@" + k.split("@", 1)[1]

    return k.replace("_", " ").title()

def _unique(seq: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for s in seq:
        if s not in seen:
            out.append(s); seen.add(s)
    return out


def _is_number_like(v: Any) -> bool:
    try:
        float(v)
        return True
    except Exception:
        return False


# canonical (lower) → alternate keys (lower) for value resolution
_ALIASES: Dict[str, List[str]] = {
    "miou": ["miou", "mean_iou"],
    "pixel_accuracy": ["pixel_accuracy", "pa", "pixel accuracy"],
    "map@0.5": ["map@0.5", "map50", "ap50", "ap@0.5"],
    "map@0.5:0.95": ["map@0.5:0.95", "map5095", "ap5095", "ap@0.5:0.95"],
    "runtime_sec": ["runtime_sec", "duration", "run time (s)"],
    "duration": ["duration", "runtime_sec", "run time (s)"],
    "f1": ["f1", "f1_score"],
}

def _lookup_metric(raw_key: str, metrics: Dict[str, Any], metrics_display: Optional[Dict[str, Any]] = None) -> Any:
    """
    Resolve a value for a YAML *raw* key from:
      1) metrics (exact / case-insensitive / aliases)
      2) metrics_display (matched by display title, case-insensitive)
    """
    metrics = metrics or {}
    ml = {str(k).lower(): v for k, v in metrics.items()}

    # 1) exact / case-insensitive / aliases from "metrics"
    if raw_key in metrics:
        return metrics[raw_key]
    v = ml.get(raw_key.lower())
    if v is not None:
        return v
    for alt in _ALIASES.get(raw_key.lower(), []):
        if alt in ml:
            return ml[alt]

    # 2) lookup by display title (case-insensitive) from "metrics_display"
    if metrics_display:
        disp = _display_name(raw_key)
        if disp in metrics_display:
            return metrics_display[disp]
        md = {str(k).lower(): v for k, v in metrics_display.items()}
        v2 = md.get(disp.lower())
        if v2 is not None:
            return v2

    return None


def _coerce_list(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [str(y) for y in x]
    return [t.strip() for t in str(x).split(",") if t.strip()]


# ============================== Widget ==============================

class MetricsTable(QWidget):
    """
    Results table that NEVER hard-codes metric columns.

    • Metric columns are always taken from the selected YAML's `eval.metrics`.
    • If YAML keys are not available, columns are derived from the first incoming metrics dict.
    • Public API is unchanged (set_filter_mode, set_current_benchmark, append_result, etc.).
    • Added replace_with_history(rows) to replace the whole table with DB history.
    """

    def __init__(self, state: AppState, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.state = state

        # Append-only storage
        self._all: List[Dict[str, Any]] = []

        # Filtering
        self._filter_mode: FilterMode = "all"   # don't hide rows when no id yet
        self._current_benchmark_id: Optional[str] = None

        # Column schema
        self._meta_cols: List[str] = ["Date", "Model", "Format", "Arch", "Run time"]
        self._metric_raw_keys: List[str] = self._read_metric_keys_from_state()  # raw YAML keys
        self._metric_cols: List[str] = [_display_name(k) for k in self._metric_raw_keys]
        self.columns: List[str] = self._meta_cols + self._metric_cols

        # UI
        self._title = QLabel("Results")
        self._title.setObjectName("panelTitle")

        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        
        self._apply_header_tooltips()
        # Extend metric columns with Combined Score (always present)
        self._combined_label = "Combined Score"
        if self._combined_label not in self._metric_cols:
            self._metric_cols = self._metric_cols + [self._combined_label]
        self.columns = self._meta_cols + self._metric_cols

        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        header = self.table.horizontalHeader()
        try:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        except Exception:
            header.setSectionResizeMode(QHeaderView.Stretch)

        # Enable sorting + connect header click for toggle behavior
        self.table.setSortingEnabled(True)
        header.sectionClicked.connect(self._on_header_clicked)

        # Restore previous sort state (desktop-friendly "URL state")
        self._settings = QSettings("AgVision", "MetricsTable")
        self._restore_sort_state_or_default()
          
        # PyQt5
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(self._title)
        layout.addWidget(self.table)

    # ---------------------------- Public API -----------------------------

    def set_task_type(self, _task: Optional[str]) -> None:
        """Kept for backward compatibility; not used here."""
        return

    def set_current_benchmark(self, benchmark_id: Optional[str]) -> None:
        self._current_benchmark_id = (str(benchmark_id) if benchmark_id else None)
        self._refresh_view()

    def set_filter_mode(self, mode: FilterMode) -> None:
        if mode not in ("current", "all"):
            return
        self._filter_mode = mode
        self._refresh_view()

    

    # ---- in set_metric_keys(...) make sure Combined Score stays at the end ----
    def set_metric_keys(self, raw_metric_keys: List[str]) -> None:
        raw = _unique([str(k).strip() for k in (raw_metric_keys or []) if str(k).strip()])
        self._metric_raw_keys = raw
        # Always append "Combined Score" display column (virtual)
        self._metric_cols = [_display_name(k) for k in self._metric_raw_keys]
        if self._combined_label not in self._metric_cols:
            self._metric_cols.append(self._combined_label)
        self.columns = self._meta_cols + self._metric_cols
        self.table.setColumnCount(len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self._apply_header_tooltips()


    def refresh_metric_keys_from_state(self) -> None:
        """Pull RAW YAML keys from AppState and rebuild columns."""
        self.set_metric_keys(self._read_metric_keys_from_state())

    def clear_all(self) -> None:
        self._all.clear()
        self.table.setRowCount(0)

    def replace_with_history(self, rows: list[dict]) -> None:
        self.clear_all()
        inferred: List[str] = []
        for r in rows:
            inferred.extend(list((r.get("metrics") or {}).keys()))
        if inferred and not self._metric_raw_keys and not self._metric_cols:
            self.set_metric_keys(inferred)
        for r in rows:
            self.append_result({
                "meta": r.get("meta", {}),
                "metrics": r.get("metrics", {}),   # <-- metrics (raw), not metrics_display
                "benchmark": r.get("benchmark"),
            })


    # ---------------------- Flexible result intake -----------------------

    def append_result(self, *args: Any, **kwargs: Any) -> None:
        """
        Robust slot handling common signatures (kept from your previous logic).
        """
        # Always prefer YAML at the moment of appending (in case user switched YAML)
        yaml_keys = self._read_metric_keys_from_state()
        if yaml_keys:
            self.set_metric_keys(yaml_keys)
        
        payload: Dict[str, Any] = {}

        # Case 1: payload dict
        if len(args) == 1 and isinstance(args[0], dict):
            payload.update(args[0])

        # Case 2: (task, benchmark, metrics[, meta])
        elif len(args) >= 2 and all(isinstance(a, (str, type(None))) for a in args[:2]):
            payload["task"] = args[0] or None
            payload["benchmark"] = args[1] or None
            if len(args) >= 3 and isinstance(args[2], dict):
                payload["metrics"] = args[2]
            if len(args) >= 4 and isinstance(args[3], dict):
                payload["meta"] = args[3]

        # Case 3: (meta_dict, metrics_display_dict, [benchmark_id])  <-- used by screen
        elif len(args) >= 2 and isinstance(args[0], dict) and isinstance(args[1], dict):
            meta_keys = {"date", "model", "format", "arch", "architecture", "duration"}
            if meta_keys.intersection({k.lower() for k in map(str, args[0].keys())}):
                payload["meta"] = args[0]
                payload["metrics_display"] = args[1]
                if len(args) >= 3 and (isinstance(args[2], str) or args[2] is None):
                    payload["benchmark"] = args[2]
            else:
                payload["metrics"] = args[0]
                payload["meta"] = args[1]

        # Merge kwargs
        payload.update(kwargs or {})

        

        # Requested metrics (force column order)
        req = _coerce_list(payload.get("requested_metrics"))
        if req:
            self.set_metric_keys(req)

        # Extract pieces
        meta_in = payload.get("meta", {}) or {}
        artifacts = payload.get("artifacts", {}) or {}
        metrics_in: Dict[str, Any] = payload.get("metrics", {}) or {}
        metrics_display = payload.get("metrics_display", {}) or {}

        # If we still have no YAML columns, fallback to first incoming metrics keys
        if not self._metric_raw_keys:
            inferred = list(metrics_in.keys()) or list(metrics_display.keys())
            self.set_metric_keys(inferred)

        # Union any newly-seen raw metric keys so nothing gets dropped
        unseen = [k for k in metrics_in.keys() if str(k).strip() and str(k).strip() not in self._metric_raw_keys]
        if unseen:
            self.set_metric_keys(self._metric_raw_keys + unseen)

        # Meta (left columns)
        duration = meta_in.get("duration", artifacts.get("runtime_sec"))

        date_val = meta_in.get("date") or meta_in.get("run_date") or "-"   
        meta = {
        "date": date_val,
        "model": meta_in.get("model") or "?",
        "format": (str(meta_in.get("format") or "").lower() or "?"),
        "arch": meta_in.get("arch") or meta_in.get("architecture") or "?",
        "duration": (
            f"{float(duration):.3f}s"
            if _is_number_like(duration)
            else (str(duration) if duration is not None else "-")
        ),
    }

        # Build a display dict strictly in YAML/display order
        row_metrics: Dict[str, Any] = {}
        for raw_key in self._metric_raw_keys:
            # When called with (meta, metrics_display) we already have display keys
            disp = _display_name(raw_key)
            if metrics_display:
                row_metrics[disp] = metrics_display.get(disp)
            else:
                row_metrics[disp] = _lookup_metric(raw_key, metrics_in, metrics_display)

        if self._combined_label not in row_metrics:
            # Try from 'metrics' (raw) under keys ['combined_score','combinedscore']
            comb = None
            for k in ("combined_score", "combinedscore"):
                if k in metrics_in:
                    comb = metrics_in[k]
                    break
            if comb is None and metrics_display:
                disp_name = self._combined_label  # "Combined Score"
                if disp_name in metrics_display:
                    comb = metrics_display[disp_name]
            row_metrics[self._combined_label] = comb

        benchmark_id = payload.get("benchmark") or payload.get("benchmark_id") or self._current_benchmark_id

        self._all.append({
            "benchmark": str(benchmark_id) if benchmark_id else None,
            "meta": meta,
            "metrics": row_metrics,
        })
        self._refresh_view()

    # ----------------------------- internals -----------------------------

    def _read_metric_keys_from_state(self) -> List[str]:
        """
        Extract RAW YAML metric keys from AppState at runtime.

        Priority order:
        1) state.current_config.eval.metrics / state.config.eval.metrics
        2) state.eval.metrics
        3) state.benchmark_summary['eval']['metrics']  or  state.benchmark_summary['metadata']['eval']['metrics']
        4) (legacy) state.selected_benchmark['eval']['metrics']
        """
        s = self.state

        # 1) current_config / config
        try:
            cfg = getattr(s, "current_config", None) or getattr(s, "config", None)
            if cfg is not None:
                eval_obj = getattr(cfg, "eval", None) or (cfg.get("eval") if isinstance(cfg, dict) else None)
                if eval_obj is not None:
                    metrics = getattr(eval_obj, "metrics", None) or (eval_obj.get("metrics") if isinstance(eval_obj, dict) else None)
                    m = _coerce_list(metrics)
                    if m:
                        return _unique(m)
        except Exception:
            pass

        # 2) state.eval
        try:
            eval_obj = getattr(s, "eval", None)
            if eval_obj is not None:
                metrics = getattr(eval_obj, "metrics", None) or (eval_obj.get("metrics") if isinstance(eval_obj, dict) else None)
                m = _coerce_list(metrics)
                if m:
                    return _unique(m)
        except Exception:
            pass

        # 3) benchmark_summary (preferred when coming from DB-backed picker)
        try:
            summ = getattr(s, "benchmark_summary", None)
            if isinstance(summ, dict):
                # YAML-like location first
                m = _coerce_list((summ.get("eval") or {}).get("metrics"))
                # DB shape fallback: metadata.eval.metrics
                if not m:
                    md = summ.get("metadata") or {}
                    m = _coerce_list((md.get("eval") or {}).get("metrics"))
                if m:
                    return _unique(m)
        except Exception:
            pass

        # 4) legacy fallback (only if some old code still sets selected_benchmark)
        try:
            sel = getattr(s, "selected_benchmark", None)
            if isinstance(sel, dict):
                m = _coerce_list((sel.get("eval") or {}).get("metrics"))
                if m:
                    return _unique(m)
        except Exception:
            pass

        return []


        # 4) legacy fallback (only if some old code still sets selected_benchmark)
        try:
            sel = getattr(s, "selected_benchmark", None)
            if isinstance(sel, dict):
                m = _coerce_list((sel.get("eval") or {}).get("metrics"))
                if m:
                    return _unique(m)
        except Exception:
            pass

        return []


    def _filtered_rows(self) -> List[Dict[str, Any]]:
        if self._filter_mode == "all":
            return list(self._all)
        if not self._current_benchmark_id:
            return list(self._all)
        return [row for row in self._all if row.get("benchmark") == self._current_benchmark_id]

    def _refresh_view(self) -> None:
        rows = self._filtered_rows()
        self.table.setRowCount(len(rows))
        self.table.setColumnCount(len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)

        for r, row in enumerate(rows):
            meta = row["meta"]
            mdisp = row["metrics"]

            # Meta cells: Date, Model, Format, Arch, Run time
            left = [
                meta.get("date", "-"),
                meta.get("model", "?"),
                meta.get("format", "?"),
                meta.get("arch", "?"),
                meta.get("duration", "-"),
            ]

            # Meta:
            for c, val in enumerate(left):
                if c == self._meta_cols.index("Run time"):
                    # numeric seconds for sorting (strip trailing 's' if present)
                    item = NumberItem(val, text=str(val))
                else:
                    item = QTableWidgetItem(str(val))
                self.table.setItem(r, c, item)

            # Metrics:
            for c, disp in enumerate(self._metric_cols, start=len(self._meta_cols)):
                v = mdisp.get(disp)
                if v is None or v == "":
                    self.table.setItem(r, c, QTableWidgetItem(""))
                    continue

                # format text if float; otherwise just str
                if isinstance(v, (int, float)) or _is_number_like(v):
                    txt = f"{float(v):.4f}"
                    item = NumberItem(v, text=txt)
                else:
                    item = QTableWidgetItem(str(v))

                self.table.setItem(r, c, item)




    def _combined_index(self) -> int:
        """Return the current column index of 'Combined Score'."""
        try:
            return self.columns.index(self._combined_label)
        except ValueError:
            return len(self._meta_cols)  # safe fallback

    def _on_header_clicked(self, section: int) -> None:
        """
        Toggle sort direction on header click and persist the state.
        """
        current_section = self.table.horizontalHeader().sortIndicatorSection()
        order = self.table.horizontalHeader().sortIndicatorOrder()
        if section == current_section:
            # toggle
            order = Qt.SortOrder.DescendingOrder if order == Qt.SortOrder.AscendingOrder else Qt.SortOrder.AscendingOrder
        else:
            # first click on a different column → default to descending for Combined Score, else ascending
            if section == self._combined_index():
                order = Qt.SortOrder.DescendingOrder
            else:
                order = Qt.SortOrder.AscendingOrder

        self.table.sortItems(section, order)
        self._persist_sort_state(section, order)
        self._paint_active_arrow(section, order)

    def _paint_active_arrow(self, section: int, order: Qt.SortOrder) -> None:
        """
        Visual indicator on the active sort column (↑ / ↓ appended to header text).
        """
        labels = list(self.columns)
        arrow = " ↓" if order == Qt.SortOrder.DescendingOrder else " ↑"
        for i in range(len(labels)):
            txt = labels[i]
            if i == section:
                if not txt.endswith((" ↑", " ↓")):
                    txt = f"{txt}{arrow}"
                else:
                    txt = txt[:-2] + arrow  # replace arrow
            else:
                if txt.endswith((" ↑", " ↓")):
                    txt = txt[:-2]
            labels[i] = txt
        self.table.setHorizontalHeaderLabels(labels)

    def _persist_sort_state(self, section: int, order: Qt.SortOrder) -> None:
        self._settings.setValue("sort/section", int(section))
        try:
            val = int(order.value)
        except Exception:
            val = int(order)
        self._settings.setValue("sort/order", val)


    def _restore_sort_state_or_default(self) -> None:
        """
        Restore previous sort from QSettings or set default:
        - default: sort by Combined Score DESC
        """
        section = self._settings.value("sort/section", None)
        order = self._settings.value("sort/order", None)

        if section is None or order is None:
            section = self._combined_index()
            order = Qt.SortOrder.DescendingOrder
        section = int(section)
        order = Qt.SortOrder(int(order)) if isinstance(order, (int, str)) else order

        # apply
        try:
            self.table.sortItems(section, order)
            self._paint_active_arrow(section, order)
        except Exception:
            pass



    def _apply_header_tooltips(self) -> None:
        """
        Apply helpful tooltips to header cells based on HEADER_HELP and METRIC_HELP.
        """
        header = self.table.horizontalHeader()
        for idx, name in enumerate(self.columns):
            item = self.table.horizontalHeaderItem(idx)
            if item is None:
                from PyQt6.QtWidgets import QTableWidgetItem  # or PyQt5 fallback above
                item = QTableWidgetItem(name)
                self.table.setHorizontalHeaderItem(idx, item)

            # Try header help first (meta columns), then metric help
            tip = HEADER_HELP.get(name)
            if tip is None:
                # normalize some known variants
                aliases = {
                    "AP@0.5:0.95": "AP@0.5:0.95",
                    "AP@0.5": "AP@0.5",
                    "mAP@0.5:0.95": "mAP@0.5:0.95",
                    "mAP@0.5": "mAP@0.5",
                    "mIoU": "mIoU",
                    "Pixel Accuracy": "Pixel Accuracy",
                    "Run time (s)": "Run time (s)",
                }
                key = aliases.get(name, name)
                tip = METRIC_HELP.get(key)

            if tip:
                item.setToolTip(tip)

