# ui/components/intent_bar.py
from __future__ import annotations
from typing import Optional, Sequence
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLineEdit, QPushButton, QLabel, QComboBox
)

from ui.utils.intent_service import IntentService, IntentPrediction
from ui.utils.intent_audit import IntentAuditLogger


class IntentBar(QWidget):
    """
    Compact input bar: user types free text, clicks "Analyze", and sees (tag, confidence).
    Adds a lightweight verification UI: user can mark prediction as correct/incorrect and
    (if wrong) choose the correct tag. All actions are logged to JSONL for later analysis.
    """
    # Emitted when a non-ERROR tag is accepted (either directly or after user confirms).
    intentResolved = pyqtSignal(str, float)

    def __init__(self,
                 intent_service: IntentService,
                 parent: Optional[QWidget] = None,
                 labels: Optional[Sequence[str]] = None) -> None:
        super().__init__(parent)
        self._svc = intent_service
        self._labels = list(labels or ["WEED_DETECTION", "PLANT_DISEASE", "FRUIT", "UAV_LOW_ALT"])
        self._audit = IntentAuditLogger()

        # Widgets
        self._input = QLineEdit(self)
        self._input.setPlaceholderText("Describe what you want to do…")

        self._btn_analyze = QPushButton("Analyze", self)

        self._lbl_tag = QLabel("Tag: —", self)
        self._lbl_conf = QLabel("Confidence: —", self)

        self._btn_ok = QPushButton("✓ Correct", self)
        self._btn_bad = QPushButton("✗ Wrong", self)
        self._combo_fix = QComboBox(self)
        self._combo_fix.addItems(self._labels)
        self._btn_apply_fix = QPushButton("Apply", self)

        # Layout
        top = QHBoxLayout()
        top.addWidget(self._input, stretch=1)
        top.addWidget(self._btn_analyze)

        mid = QHBoxLayout()
        mid.addWidget(self._lbl_tag)
        mid.addWidget(self._lbl_conf)
        mid.addStretch(1)

        ver = QHBoxLayout()
        ver.addWidget(self._btn_ok)
        ver.addWidget(self._btn_bad)
        ver.addWidget(self._combo_fix)
        ver.addWidget(self._btn_apply_fix)
        ver.addStretch(1)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(mid)
        root.addLayout(ver)
        self.setLayout(root)

        # Initial state
        self._pred: Optional[IntentPrediction] = None
        self._combo_fix.setEnabled(False)
        self._btn_apply_fix.setEnabled(False)

        # Wiring
        self._btn_analyze.clicked.connect(self._on_analyze)
        self._btn_ok.clicked.connect(self._on_mark_correct)
        self._btn_bad.clicked.connect(self._on_mark_wrong)
        self._btn_apply_fix.clicked.connect(self._on_apply_fix)

        if not self._svc.available:
            self._input.setEnabled(False)
            self._btn_analyze.setEnabled(False)
            self._lbl_tag.setText("Tag: model not found")
            self._lbl_conf.setText("Confidence: —")
            self._btn_ok.setEnabled(False)
            self._btn_bad.setEnabled(False)

    # ----------------------------- actions -----------------------------

    def _on_analyze(self) -> None:
        text = (self._input.text() or "").strip()
        if not text:
            self._lbl_tag.setText("Tag: ERROR (empty input)")
            self._lbl_conf.setText("Confidence: 0.00")
            self._pred = None
            return

        pred: IntentPrediction = self._svc.predict(text)
        self._pred = pred
        self._lbl_tag.setText(f"Tag: {pred.tag}")
        self._lbl_conf.setText(f"Confidence: {pred.confidence:.2f}")

        # Reset verification controls
        self._combo_fix.setEnabled(False)
        self._btn_apply_fix.setEnabled(False)

        # If non-ERROR, allow user to confirm or correct
        if pred.tag != self._svc.ERROR_TAG:
            # No-op here; wait for user to click ✓ or ✗
            pass

    def _log(self, is_correct: Optional[bool], corrected: Optional[str]) -> None:
        """Write a JSONL audit record (best-effort)."""
        try:
            text = (self._input.text() or "").strip()
            # Try to capture the route from config if available via parent state
            mapping = {}
            try:
                st = getattr(self.parent(), "state", None)
                mapping_all = getattr(getattr(st, "config").nlp, "intent_mapping", {}) if st else {}
                if isinstance(mapping_all, dict):
                    mapping = mapping_all.get(self._pred.tag if self._pred else "", {}) or {}
                else:
                    mapping = vars(getattr(mapping_all, self._pred.tag)) if (self._pred and hasattr(mapping_all, self._pred.tag)) else {}
            except Exception:
                mapping = {}

            self._audit.log(
                text=text,
                predicted_tag=self._pred.tag if self._pred else "ERROR",
                confidence=float(self._pred.confidence) if self._pred else 0.0,
                mapping_route=mapping,
                is_correct=is_correct,
                corrected_tag=corrected,
            )
        except Exception:
            pass

    def _on_mark_correct(self) -> None:
        if not self._pred or self._pred.tag == self._svc.ERROR_TAG:
            return
        self._log(is_correct=True, corrected=None)
        # Proceed with the predicted tag
        self.intentResolved.emit(self._pred.tag, self._pred.confidence)

    def _on_mark_wrong(self) -> None:
        if not self._pred:
            return
        # Enable correction UI
        self._combo_fix.setEnabled(True)
        self._btn_apply_fix.setEnabled(True)

    def _on_apply_fix(self) -> None:
        if not self._pred:
            return
        fixed = self._combo_fix.currentText()
        self._log(is_correct=False, corrected=fixed)
        # Proceed with the corrected tag
        self.intentResolved.emit(fixed, self._pred.confidence)
