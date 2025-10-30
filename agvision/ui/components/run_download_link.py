# ui/components/run_download_link.py
"""
A tiny widget that shows a single hyperlink:
   "Download all artifacts of this run"

Behavior:
  - Hidden by default.
  - Exposes `show_for_run(run_id: str, dest_dir: Path)` to arm the link.
  - When clicked, it immediately starts a background download of all keys
    under artifacts/{run_id}/ and metrics/{run_id}/ to dest_dir.
  - No run_id input field. No browsing other runs.

Recommended dest_dir:
  - The local run directory you already use for outputs (e.g., state.run_dir),
    or a fixed "Downloads/AgVision/<run_id>" folder you control.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QThreadPool
from PyQt6.QtWidgets import QWidget, QLabel, QHBoxLayout, QMessageBox

from agvision.ui.workers.download_all_current_run import DownloadAllCurrentRunWorker


class RunDownloadLink(QWidget):
    """Single hyperlink that triggers a bulk download for the current run."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool.globalInstance()
        self._run_id: Optional[str] = None
        self._dest_dir: Optional[Path] = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.link = QLabel(self)
        self.link.setTextFormat(Qt.TextFormat.RichText)
        self.link.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.link.setOpenExternalLinks(False)
        self.link.setText('<a href="#dl">Download all artifacts of this run</a>')
        self.link.linkActivated.connect(self._on_click)

        self.status = QLabel("", self)
        self.status.setStyleSheet("color: gray;")

        layout.addWidget(self.link)
        layout.addWidget(self.status, 1)

        self.setVisible(False)

    def show_for_run(self, run_id: str, dest_dir: Path) -> None:
        """Arm and show the link for the given run_id and destination directory."""
        self._run_id = run_id
        self._dest_dir = Path(dest_dir)
        self.status.setText(f" → target: {self._dest_dir}")
        self.setVisible(bool(run_id))

    # -------- internals --------
    def _on_click(self, _href: str) -> None:
        if not self._run_id or not self._dest_dir:
            QMessageBox.warning(self, "Artifacts", "Run is not ready for download.")
            return

        worker = DownloadAllCurrentRunWorker(self._run_id, self._dest_dir, preserve_structure=True)
        worker.signals.started.connect(lambda rid, d: self._toast(f"Starting download for {rid} …"))
        worker.signals.finished.connect(lambda rid, n: self._toast(f"Downloaded {n} files for {rid}"))
        worker.signals.failed.connect(lambda rid, e: self._toast(f"Failed for {rid}: {e}"))

        self.pool.start(worker)

    def _toast(self, msg: str) -> None:
        # Keep it simple; you already have a progress/log panel if you prefer.
        QMessageBox.information(self, "Artifacts", msg)
