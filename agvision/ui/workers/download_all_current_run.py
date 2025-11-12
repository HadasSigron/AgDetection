# ui/workers/download_all_current_run.py
"""
QRunnable that downloads *all* artifacts (+metrics) for the current run_id
into a chosen local folder, without any extra UI prompts.

Relies on:
  core.io.artifacts_current.download_all_for_run
"""

from __future__ import annotations

from pathlib import Path
from PyQt6.QtCore import QObject, pyqtSignal, QRunnable

from agvision.core.io.artifacts_current import download_all_for_run


class DownloadAllSignals(QObject):
    """Signals for bulk download."""
    started = pyqtSignal(str, str)       # run_id, dest
    finished = pyqtSignal(str, int)      # run_id, n_files
    failed = pyqtSignal(str, str)        # run_id, error


class DownloadAllCurrentRunWorker(QRunnable):
    """
    Non-blocking worker that downloads all artifacts for a run to dest_dir.
    """

    def __init__(self, run_id: str, dest_dir: Path, preserve_structure: bool = True) -> None:
        super().__init__()
        self.run_id = run_id
        self.dest_dir = Path(dest_dir)
        self.preserve_structure = preserve_structure
        self.signals = DownloadAllSignals()

    def run(self) -> None:  # type: ignore[override]
        try:
            self.signals.started.emit(self.run_id, str(self.dest_dir))
            n = download_all_for_run(self.run_id, self.dest_dir, self.preserve_structure)
            self.signals.finished.emit(self.run_id, n)
        except Exception as e:  # pragma: no cover
            self.signals.failed.emit(self.run_id, str(e))
