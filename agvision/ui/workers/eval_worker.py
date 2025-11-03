from __future__ import annotations
from typing import Any, Dict, Optional
import traceback

# Qt (prefer PyQt6; allow PyQt5)
try:  # pragma: no cover
    from PyQt6.QtCore import QObject, QRunnable, pyqtSignal
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QObject, QRunnable, pyqtSignal

# Facade (no direct DB in UI)
from agvision.core.runners.api import RunnerAPI


class WorkerSignals(QObject):
    """
    Qt signals for long-running evaluation jobs.

    started  : ()
    progress : (int,)
    message  : (str,)
    error    : (str,)
    result   : (object,)   # single dict payload
    finished : (object,)   # final payload (same shape)
    """
    started = pyqtSignal()
    progress = pyqtSignal(int)
    message = pyqtSignal(str)
    error = pyqtSignal(str)
    result = pyqtSignal(object)
    finished = pyqtSignal(object)


class EvalWorker(QRunnable):
    """
    UI background worker. Delegates the entire evaluation orchestration to RunnerAPI.
    UI remains thin; no DB logic here.
    """

    def __init__(
        self,
        *,
        benchmark_yaml: Optional[str] = None,
        auto_model: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        cancel_token: Any | None = None,
        # legacy args (ignored):
        task: Optional[str] = None,
        dataset: Any | None = None,
        config: Dict[str, Any] | Any | None = None,
    ) -> None:
        super().__init__()
        self.benchmark_yaml = benchmark_yaml
        self.auto_model = auto_model or {}
        self.model_name = model_name
        self.overrides = overrides or {}
        self.cancel_token = cancel_token

        self.signals = WorkerSignals()

    def run(self) -> None:
        self.signals.started.emit()
        self.signals.message.emit("[EvalWorker] Starting evaluation (business-layer orchestration)...")

        try:
            if not self.benchmark_yaml:
                raise ValueError("EvalWorker: YAML path is required.")

            payload = RunnerAPI().evaluate_yaml(
                benchmark_yaml=str(self.benchmark_yaml),
                auto_model=self.auto_model or {},
                model_name=self.model_name,
                overrides=self.overrides or {},
                cancel_token=self.cancel_token,
            )

            if payload.get("error"):
                self.signals.error.emit(str(payload["error"]))

            self.signals.result.emit(payload)
            self.signals.finished.emit(payload)

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})
