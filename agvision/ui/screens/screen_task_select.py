# ui/screens/screen_task_select.py
from __future__ import annotations
from typing import Optional
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QHBoxLayout, QRadioButton, QPushButton, QButtonGroup, QMessageBox
)

# Keep this import as in your project structure; if your package root is "agvision", this is fine.
from agvision.ui.state.app_state import AppState

from ui.components.intent_bar import IntentBar
from ui.utils.intent_service import IntentService


class TaskSelectScreen(QWidget):
    """
    Screen #1: choose the task OR type a free-text intent.
    - The IntentBar predicts a tag and we route to the next screen with a pre-filled state.
    - Manual radio buttons remain as a manual fallback.
    """
    continue_requested = pyqtSignal()

    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)

        title = QLabel("Choose a task")
        title.setObjectName("h1")
        title.setStyleSheet("#h1{font-size:28px;font-weight:600;margin:16px 0}")
        layout.addWidget(title)

        # Intent service loads once; IntentBar disables itself if model is unavailable.
        svc = IntentService.load(
            embed_model_name_or_path=getattr(self.state.config.nlp, "intent_embed_model", None),
            embed_clf_path=str(getattr(self.state.config.nlp, "intent_embed_clf_path", "")),
            tfidf_clf_path=str(getattr(self.state.config.nlp, "intent_tfidf_clf_path", "")),
            confidence_threshold=float(getattr(self.state.config.nlp, "intent_threshold", 0.55)),
            top_margin_threshold=float(getattr(self.state.config.nlp, "intent_margin", 0.07)),
        )
        self.intent_bar = IntentBar(intent_service=svc, parent=self)
        self.intent_bar.intentResolved.connect(self._on_intent_resolved)
        layout.addWidget(self.intent_bar)

        # Manual task selection as a fallback (kept from your original UI)
        self.group = QButtonGroup(self)
        row = QHBoxLayout()
        for name in ("Detection", "Classification", "Segmentation"):
            rb = QRadioButton(name)
            rb.setProperty("task", name)  # store canonical value on the widget
            self.group.addButton(rb)
            row.addWidget(rb)
        layout.addLayout(row)

        btn = QPushButton("Continue")
        btn.clicked.connect(self._on_continue)
        layout.addWidget(btn)
        layout.addStretch(1)

    # ---------------------------- Handlers ----------------------------

    def _on_continue(self) -> None:
        """
        Manual path: user clicked Continue without using IntentBar.
        Normalize and store the chosen task; keep domain/benchmark as-is.
        """
        checked = self.group.checkedButton()
        # Use AppState setter to normalize any value into canonical TaskType
        chosen = checked.property("task") if checked else "Detection"
        self.state.set_task_type(chosen)
        self.continue_requested.emit()

    def _on_intent_resolved(self, tag: str, confidence: float) -> None:
        """
        Automatic path: IntentBar emitted a non-ERROR tag.
        Map tag -> route from config and apply to AppState, then navigate forward.
        Supports both dict and SimpleNamespace for intent_mapping.
        """
        # Read mapping from config (may be dict or SimpleNamespace)
        mapping = getattr(self.state.config.nlp, "intent_mapping", {}) or {}

        # Extract route for the given tag from mapping
        if isinstance(mapping, dict):
            route = mapping.get(tag)
        else:
            # SimpleNamespace fallback
            route = getattr(mapping, tag, None)

        if not route:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "Intent", f"No mapping defined for tag: {tag}")
            return

        # If route itself might be a SimpleNamespace, normalize it to a dict-like view
        if not isinstance(route, dict):
            try:
                route = vars(route)  # SimpleNamespace -> dict
            except Exception:
                route = {"task": None, "tab": None, "benchmark": None}

        # Apply normalized route into the state (task/domain/benchmark)
        self.state.apply_intent_route(route)

        # Continue to the next screen
        self.continue_requested.emit()

