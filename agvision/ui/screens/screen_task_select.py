# ui/screens/screen_task_select.py
from __future__ import annotations

"""
Screen #1: Task selection + text-to-command entry.

Flow:
- User types free text and clicks "Analyze" in the IntentBar.
- IntentBar predicts Tag (+confidence) and optionally Task (+confidence).
- We resolve Tab from Tag (via config.nlp.intent_tab_map).
- We choose the best Benchmark for (Task, Tab) using BenchmarkRouter and the user's text.
- A confirmation dialog (when enabled) allows the user to approve/reject the route before navigating.
- The decision (accepted/rejected) is logged to runs/intent_audit/<YYYY-MM-DD>/audit.jsonl.
- Manual fallback: user can pick a Task radio and click Continue; we still propose a benchmark and log it.

Requirements:
- ui/utils/intent_service.py (provides IntentService with Tag+Task heads)
- ui/utils/benchmark_router.py (semantic router for choosing among multiple benchmarks per (Task×Tab))
- ui/components/intent_bar.py (the input bar; exposes .prediction with meta)
- ui/state/app_state.py (provides setters: set_task_type, set_domain, set_benchmark)
- ui/app.py must populate state.config from YAML (configs/app.desktop.yaml)
"""

from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path
from datetime import datetime
import json

from PyQt6.QtCore import pyqtSignal, QTimer, Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QHBoxLayout, QRadioButton, QPushButton,
    QButtonGroup, QMessageBox, QCheckBox
)

from agvision.ui.state.app_state import AppState
from agvision.ui.components.intent_bar import IntentBar
from agvision.ui.utils.intent_service import IntentService
from agvision.ui.utils.benchmark_router import BenchmarkRouter


class TaskSelectScreen(QWidget):
    """Screen #1: route the user from free text to the proper Runner state."""
    continue_requested = pyqtSignal()

    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        self._build()

    # ---------------------------------------------------------------------
    # UI building
    def _build(self) -> None:
        """
        Build the first screen: task selection + intent bar.

        Visual appearance is controlled by the global QSS:
        - root widget: objectName='rootScreen'
        - main title: objectName='h1'
        - route preview: uses subtitle-like styling via QSS or inline color.
        """
        # Let the global stylesheet know this is a root screen
        self.setObjectName("rootScreen")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 32, 32, 32)
        layout.setSpacing(12)

        # --- Title ---
        title = QLabel("Choose a task")
        title.setObjectName("h1")        # styled in main.qss
        layout.addWidget(title)

        # Load NLP config (made available by ui/app.py from YAML)
        try:
            nlp_cfg = getattr(self.state.config, "nlp", None)
        except Exception:
            nlp_cfg = None

        svc = IntentService.load(
            embed_model_name_or_path=getattr(nlp_cfg, "intent_embed_model", "all-MiniLM-L6-v2") if nlp_cfg else "all-MiniLM-L6-v2",
            embed_clf_path=str(getattr(nlp_cfg, "intent_embed_clf_path", "")) if nlp_cfg else "",
            tfidf_clf_path=str(getattr(nlp_cfg, "intent_tfidf_clf_path", "")) if nlp_cfg else "",
            confidence_threshold=float(getattr(nlp_cfg, "intent_threshold", 0.55)) if nlp_cfg else 0.55,
            top_margin_threshold=float(getattr(nlp_cfg, "intent_margin", 0.07)) if nlp_cfg else 0.07,
            task_clf_path=str(getattr(nlp_cfg, "task_clf_path", "")) if nlp_cfg else None,
        )

        # --- Intent input bar ---
        self.intent_bar = IntentBar(intent_service=svc, parent=self)
        self.intent_bar.intentResolved.connect(self._on_intent_resolved)
        layout.addWidget(self.intent_bar)

        # --- Route preview label ---
        self._lbl_route = QLabel("Route → Task=— | Tab=— | Benchmark=—", self)
        # self._lbl_route.setObjectName("subtitle")
        self._lbl_route.setStyleSheet("color:#9aa0a6; margin:6px 0 10px 2px;")
        layout.addWidget(self._lbl_route)

        # --- Confirmation toggle ---
        self._chk_confirm = QCheckBox("Confirm route before navigating", self)
        self._chk_confirm.setChecked(True)
        self._chk_confirm.setToolTip("When enabled, a Yes/No dialog appears before navigation.")
        layout.addWidget(self._chk_confirm)

        # --- Benchmark router (semantic chooser among candidates for (Task×Tab)) ---
        self._bench_router = BenchmarkRouter(
            encoder_name_or_path=getattr(nlp_cfg, "intent_embed_model", None) if nlp_cfg else None,
            benchmarks_cfg=list(getattr(nlp_cfg, "benchmarks", []) or []) if nlp_cfg else [],
        )

        # --- Manual Task radios (fallback if user wants to override) ---
        self.group = QButtonGroup(self)
        row = QHBoxLayout()
        row.setSpacing(16)
        for name in ("Detection", "Classification", "Segmentation"):
            rb = QRadioButton(name)
            rb.setProperty("task", name)
            self.group.addButton(rb)
            row.addWidget(rb)
        layout.addLayout(row)

        # --- Continue button (manual path) ---
        btn = QPushButton("Continue")
        btn.clicked.connect(self._on_continue)
        layout.addWidget(btn)

        layout.addStretch(1)


    # ---------------------------------------------------------------------
    # Helpers

    def _resolve_tab_from_tag(self, tag: str) -> Optional[str]:
        """Map Tag → Tab using config.nlp.intent_tab_map (dict or SimpleNamespace)."""
        try:
            nlp_cfg = getattr(self.state.config, "nlp", None)
            tab_map = getattr(nlp_cfg, "intent_tab_map", {}) if nlp_cfg else {}

            if not isinstance(tab_map, dict):
                tab_map = {
                    k: getattr(tab_map, k)
                    for k in dir(tab_map)
                    if not k.startswith("_")
                }

            key = str(tag).strip()
            key_up = key.upper()

            tab = (
                tab_map.get(key)
                or tab_map.get(key_up)
                or tab_map.get(key.lower())
            )
            if tab:
                return tab

            fallback = {
                "WEED": "Weed",
                "WEED_DETECTION": "Weed",
                "PLANT_DISEASE": "Plant Disease",
                "FRUIT": "Fruit",
                "UAV_LOW_ALT": "Low-altitude Drone Imagery",
            }
            return fallback.get(key_up)
        except Exception:
            return None


    def _choose_benchmark(self, user_text: str, task: str, tab: str) -> Optional[str]:
        """Ask the semantic router to choose the best benchmark for (Task, Tab)."""
        try:
            return self._bench_router.choose_best(user_text, task, tab)
        except Exception:
            return None

    def _audit(self, *, user_text: str, tag: str, tag_conf: float,
               task: str, tab: str, benchmark: Optional[str],
               accepted: bool) -> None:
        """
        Append a JSON line with the route decision for offline review/debug.
        Path: runs/intent_audit/<YYYY-MM-DD>/audit.jsonl
        """
        try:
            day = datetime.now().strftime("%Y-%m-%d")
            out_dir = Path("runs") / "intent_audit" / day
            out_dir.mkdir(parents=True, exist_ok=True)
            row = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "text": user_text,
                "tag": tag,
                "tag_confidence": float(tag_conf),
                "task": task,
                "tab": tab,
                "benchmark": benchmark,
                "accepted": bool(accepted),
            }
            with (out_dir / "audit.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            # Never crash on logging
            pass

    def _apply_and_continue(self, *, task: str, tab: str, bench: Optional[str]) -> None:
        """
        Apply the chosen route into AppState and navigate to the Runner.
        """
        self.state.set_task_type(task)
        self.state.set_domain(tab)
        if bench:
            self.state.set_benchmark(bench)

        # Sync radios to the applied task
        for btn in self.group.buttons():
            btn.setChecked(btn.property("task") == (self.state.taskType or "Detection"))

        # Move on
        self.continue_requested.emit()

    # ---------------------------------------------------------------------
    # NLP-driven path

    def _on_intent_resolved(self, tag: str, confidence: float) -> None:
        """
        Automatic path after IntentBar predicted a non-ERROR Tag.
        - Resolve Tab (from Tag map).
        - Resolve Task (from multi-head prediction if available; else from manual/default).
        - Propose a Benchmark via the router.
        - Show a confirmation dialog (when enabled).
        - Log the decision; apply & navigate only if accepted.
        """
        pred = getattr(self.intent_bar, "prediction", None)
        user_text = getattr(self.intent_bar, "_input", None).text().strip() if getattr(self.intent_bar, "_input", None) else ""

        # 1) Tab ← Tag map
        tab = self._resolve_tab_from_tag(tag) or self.state.domain

        # 2) Task ← predicted or manual/default
        task = (pred.task if pred and pred.task else None)
        if task is None:
            checked = self.group.checkedButton()
            task = checked.property("task") if checked else (self.state.taskType or "Detection")

        # 3) Benchmark suggestion
        bench = self._choose_benchmark(user_text, task, tab)

        # 4) Preview (always)
        self._lbl_route.setText(f"Route → Task={task or '—'} | Tab={tab or '—'} | Benchmark={bench or '—'}")

        # 5) Confirmation (optional)
        accepted = True
        if self._chk_confirm.isChecked():
            task_info = ""
            if pred and pred.task and pred.task_confidence is not None:
                task_info = f"\nTask confidence: {pred.task} ({pred.task_confidence:.2f})"
            msg = QMessageBox(self)
            msg.setWindowTitle("Confirm route")
            msg.setText(
                "Proceed with this route?\n"
                f"\n• Tag: {tag} (conf={confidence:.2f})"
                f"\n• Task: {task}"
                f"\n• Tab:  {tab}"
                f"\n• Benchmark: {bench or '—'}"
                f"{task_info}"
            )
            msg.setIcon(QMessageBox.Icon.Question)
            msg.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            accepted = (msg.exec() == QMessageBox.StandardButton.Yes)

        # 6) Audit
        self._audit(
            user_text=user_text, tag=tag, tag_conf=confidence,
            task=task, tab=tab, benchmark=bench, accepted=accepted
        )

        # 7) Apply & navigate if accepted
        if accepted:
            self._apply_and_continue(task=task, tab=tab, bench=bench)

    # ---------------------------------------------------------------------
    # Manual path

    def _on_continue(self) -> None:
        """
        Manual path: user picks a Task radio and clicks Continue.
        We still attempt to choose a benchmark using the same semantic router
        and log the decision as accepted manually.
        """
        checked = self.group.checkedButton()
        chosen_task = checked.property("task") if checked else "Detection"

        tab = self.state.domain
        text = getattr(self.intent_bar, "_input", None).text().strip() if getattr(self.intent_bar, "_input", None) else ""
        bench = self._choose_benchmark(text, chosen_task, tab)

        # Preview
        self._lbl_route.setText(f"Route → Task={chosen_task or '—'} | Tab={tab or '—'} | Benchmark={bench or '—'}")

        # Manual accept is always True here
        self._audit(
            user_text=text, tag="(manual)", tag_conf=1.0,
            task=chosen_task, tab=tab, benchmark=bench, accepted=True
        )
        self._apply_and_continue(task=chosen_task, tab=tab, bench=bench)
