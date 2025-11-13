# """Progress panel (placeholder)."""

from __future__ import annotations
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QProgressBar, QTextEdit


class ProgressPanel(QWidget):
    """Displays progress percentage and live logs."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self) -> None:
        """
        Build the progress/logs panel.
        Card look comes from global QSS.
        """
        self.setObjectName("panel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Run progress")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        self.bar = QProgressBar(self)
        layout.addWidget(self.bar)

        self.logs = QTextEdit(self)
        self.logs.setReadOnly(True)
        layout.addWidget(self.logs)


    def reset(self):
        self.bar.setValue(0)
        self.logs.clear()

    def on_progress(self, value):
        """Update progress bar. Accepts int or float."""
        self.bar.setValue(int(value))

    def on_log(self, text: str):
        self.logs.append(text)
