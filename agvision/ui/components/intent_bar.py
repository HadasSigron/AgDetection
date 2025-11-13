# ui/components/intent_bar.py
from __future__ import annotations

"""
Compact input bar for intent prediction:
- User types free text and clicks "Analyze".
- Shows Tag + Confidence.
- Shows DEBUG strip: Tag top-2 scores and Task + TaskConfidence (if available).
- Emits intentResolved(tag, confidence) on non-ERROR predictions.
- Stores last prediction in self._pred so screens can use .task / .task_confidence.
"""

from typing import Optional, Sequence, List, Tuple
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLineEdit, QPushButton, QLabel
)

from ui.utils.intent_service import IntentService, IntentPrediction


class IntentBar(QWidget):
    """
    Minimal, production-ready intent bar widget.
    """
    # Emitted when a non-ERROR tag is predicted (screen will handle routing).
    intentResolved = pyqtSignal(str, float)

    def __init__(
        self,
        intent_service: IntentService,
        parent: Optional[QWidget] = None,
        allowed_tags: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(parent)
        self._svc = intent_service
        self._allowed_tags = set(allowed_tags or [])
        self._pred: Optional[IntentPrediction] = None
        self.setObjectName("intentBar")


        # --- Widgets ---
        self._input = QLineEdit(self)
        self._input.setPlaceholderText("Describe what you want to do…")

        self._btn_analyze = QPushButton("Analyze", self)

        self._lbl_tag = QLabel("Tag: —", self)
        self._lbl_conf = QLabel("Confidence: —", self)
        self._lbl_debug = QLabel("Debug: —", self)
        self._lbl_debug.setObjectName("debugText")


        # --- Layout ---
        top = QHBoxLayout()
        top.addWidget(self._input, stretch=1)
        top.addWidget(self._btn_analyze)

        mid = QHBoxLayout()
        mid.addWidget(self._lbl_tag)
        mid.addWidget(self._lbl_conf)
        mid.addStretch(1)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(mid)
        root.addWidget(self._lbl_debug)
        self.setLayout(root)

        # --- Wiring ---
        self._btn_analyze.clicked.connect(self._on_analyze)

        # --- Availability guard ---
        print(self._svc.available)
        if not getattr(self._svc, "available", False):
            self._input.setEnabled(False)
            self._btn_analyze.setEnabled(False)
            self._lbl_tag.setText("Tag: model not found")
            self._lbl_conf.setText("Confidence: —")
            self._lbl_debug.setText("Debug: —")

    # ---------------------------------------------------------------------

    def _format_top2(self, dist: List[float], classes: List[str]) -> str:
        pairs: List[Tuple[float, str]] = list(zip(dist, classes))
        pairs.sort(key=lambda x: x[0], reverse=True)
        top2 = pairs[:2]
        return " / ".join(f"{c}:{p:.2f}" for p, c in top2)

    def _on_analyze(self) -> None:
        text = (self._input.text() or "").strip()
        if not text:
            self._lbl_tag.setText("Tag: ERROR (empty input)")
            self._lbl_conf.setText("Confidence: 0.00")
            self._lbl_debug.setText("Debug: —")
            self._pred = None
            return

        pred: IntentPrediction = self._svc.predict(text)
        self._pred = pred

        self._lbl_tag.setText(f"Tag: {pred.tag}")
        self._lbl_conf.setText(f"Confidence: {pred.confidence:.2f}")

        # Build debug strip: tag top-2 + task(+conf) if present
        tag_meta = (pred.meta or {}).get("tag", {})
        dist = tag_meta.get("dist", [])
        classes = tag_meta.get("classes", [])
        top2_str = self._format_top2(dist, classes) if dist and classes else "n/a"
        task_piece = f" | task={pred.task} ({(pred.task_confidence or 0.0):.2f})" if pred.task else ""
        self._lbl_debug.setText(f"Debug: {top2_str}{task_piece}")

        # If prediction is accepted (not ERROR), emit signal for routing.
        if pred.tag != self._svc.ERROR_TAG:
            # If allowed_tags specified, ensure tag is allowed; otherwise proceed.
            if self._allowed_tags and pred.tag not in self._allowed_tags:
                # show but do not emit; consumer may decide how to handle
                return
            self.intentResolved.emit(pred.tag, pred.confidence)

    # ---------------------------------------------------------------------

    @property
    def prediction(self) -> Optional[IntentPrediction]:
        """Expose latest prediction to the parent screen."""
        return self._pred

    def setText(self, text: str) -> None:
        """Convenience for tests/demos."""
        self._input.setText(text or "")

    def clear(self) -> None:
        """Clear input and labels."""
        self._input.clear()
        self._lbl_tag.setText("Tag: —")
        self._lbl_conf.setText("Confidence: —")
        self._lbl_debug.setText("Debug: —")
        self._pred = None
