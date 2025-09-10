# """Benchmark picker: ID + Load + summary/errors (placeholder)."""

from __future__ import annotations
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QLineEdit, QPushButton, QTextEdit

from agvision.ui.state.app_state import AppState


class BenchmarkPicker(QWidget):
    """Benchmark selection panel (ID + summary)."""
    def __init__(self, state: AppState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state
        self._build()

    def _build(self):
        self.setObjectName("panel")
        self.setStyleSheet("#panel{border:1px solid #ccc;border-radius:8px;padding:10px}")
        layout = QVBoxLayout(self)

        title = QLabel("Benchmark")
        title.setStyleSheet("font-weight:600")
        layout.addWidget(title)

        self.ed_id = QLineEdit()
        self.ed_id.setPlaceholderText("Benchmark ID (according to current domain)")
        layout.addWidget(self.ed_id)

        btn = QPushButton("Load")
        btn.clicked.connect(self._load)
        layout.addWidget(btn)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setPlaceholderText("Benchmark summary will appear here…")
        layout.addWidget(self.txt_summary)

    def on_domain_changed(self):
        # Clear selection when domain (tab) changes
        self.state.benchmark_id = None
        self.state.benchmark_summary = {}
        self.ed_id.clear()
        self.txt_summary.clear()

    def _load(self):
        bench_id = self.ed_id.text().strip()
        if not bench_id:
            self.txt_summary.setPlainText("Please enter a Benchmark ID.")
            return

        # TODO: validate against data/benchmarks registry and current domain
        self.state.benchmark_id = bench_id
        self.state.benchmark_summary = {
            "name": bench_id,
            "n_samples": "?",
            "n_classes": "?",
            "splits": ["val"],
            "domain": self.state.domain,
        }
        self.txt_summary.setPlainText(
            f"ID: {bench_id}\nDomain: {self.state.domain}\nSamples: ?\nClasses: ?\nSplits: val"
        )
