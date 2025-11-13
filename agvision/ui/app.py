# """PyQt application entry-point (placeholder)."""
from __future__ import annotations
import onnxruntime
import sys

import torch
from pathlib import Path
from PyQt6.QtWidgets import QApplication, QStackedWidget

from agvision.ui.state.app_state import AppState
from agvision.ui.screens.screen_task_select import TaskSelectScreen
from agvision.ui.screens.screen_runner import RunnerScreen


def _load_styles(app: QApplication) -> None:
    """
    Load the global Qt stylesheet (QSS) from ui/styles/main.qss if it exists.
    """
    style_path = Path(__file__).resolve().parent / "styles" / "main.qss"
    if style_path.exists():
        with style_path.open("r", encoding="utf-8") as f:
            app.setStyleSheet(f.read())
            
class App(QApplication):
    def __init__(self, argv: list[str]):
        super().__init__(argv)
        self.setApplicationName("GVision")
        self.setOrganizationName("GVision-Team")

        # Global shared state for the whole UI
        self.state = AppState()

        # Screen stack: Task selection → Runner
        self.stack = QStackedWidget()
        self.stack.setWindowTitle("GVision – Model Evaluation")
        self.stack.setMinimumSize(1100, 720)

        # Screen 1 — pick task type
        self.screen_task = TaskSelectScreen(self.state)
        self.screen_task.continue_requested.connect(self._go_to_runner)
        self.stack.addWidget(self.screen_task)

        # Screen 2 — domains + run workflow
        self.screen_runner = RunnerScreen(self.state)
        self.stack.addWidget(self.screen_runner)
        self.stack.setCurrentWidget(self.screen_task)
        self.stack.show()


    def _go_to_runner(self) -> None:
        """
        Navigate from TaskSelectScreen to RunnerScreen and make sure
        the runner reflects the current AppState (task, domain, benchmark).
        """
        # Sync RunnerScreen from the updated AppState (domain → correct tab)
        if hasattr(self.screen_runner, "sync_from_state"):
            self.screen_runner.sync_from_state()
        elif hasattr(self.screen_runner, "on_task_changed"):
            # Fallback for older implementations
            self.screen_runner.on_task_changed()

        self.stack.setCurrentWidget(self.screen_runner)

def main():
    # Allow running from repo root or from ui/
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Create the application
    app = App(sys.argv)

    # Load global stylesheet ONCE
    _load_styles(app)

    # Start event loop
    sys.exit(app.exec())





if __name__ == "__main__":
    main()
