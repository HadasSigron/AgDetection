# """PyQt application entry-point (placeholder)."""
from __future__ import annotations
import onnxruntime
import sys
from pathlib import Path
from PyQt6.QtWidgets import QApplication, QStackedWidget
from pathlib import Path
from dotenv import load_dotenv, find_dotenv
from agvision.ui.state.app_state import AppState
from agvision.ui.screens.screen_task_select import TaskSelectScreen
from agvision.ui.screens.screen_runner import RunnerScreen
import yaml  

from types import SimpleNamespace


class App(QApplication):
    def __init__(self, argv: list[str]):
        super().__init__(argv)
        self.setApplicationName("GVision")
        self.setOrganizationName("GVision-Team")

        # Global shared state for the whole UI
        self.state = AppState()

        def _dict_to_ns(d: dict) -> SimpleNamespace:
            def rec(x):
                if isinstance(x, dict):
                    return SimpleNamespace(**{k: rec(v) for k, v in x.items()})
                if isinstance(x, list):
                    return [rec(v) for v in x]
                return x
            return rec(d)

        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "app.desktop.yaml"
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            # Keep only the sections we actually use (nlp). Provide defaults if missing.
            nlp_cfg = raw.get("nlp", {})
            self.state.config = _dict_to_ns({"nlp": nlp_cfg})
# -------------------------------------------------------------------------------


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


    def _go_to_runner(self):
        # Make sure the runner reflects the just-selected task/tab/benchmark
        if hasattr(self.screen_runner, "sync_from_state"):
            try:
                self.screen_runner.sync_from_state()
            except Exception:
                pass
        elif hasattr(self.screen_runner, "on_task_changed"):
            # Backward-compat: at least refresh by task if sync_from_state is missing
            try:
                self.screen_runner.on_task_changed()
            except Exception:
                pass

        self.stack.setCurrentWidget(self.screen_runner)


def main():
    # Allow running from repo root or from ui/
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    app = App(sys.argv)
    sys.exit(app.exec())





if __name__ == "__main__":
    main()
