from __future__ import annotations
from typing import Any, Dict, Optional
import traceback

# Qt (prefer PyQt6; allow PyQt5)
try:  # pragma: no cover
    from PyQt6.QtCore import QObject, QRunnable, pyqtSignal
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QObject, QRunnable, pyqtSignal

# Facade / business-layer orchestration
# We try RunnerGateway first; if not available, fall back to RunnerAPI.evaluate_yaml
try:
    from agvision.core.runners.api import RunnerGateway  # business-layer (DB, jobs, etc.)
    _HAS_GATEWAY = True
except Exception:
    RunnerGateway = None  # type: ignore
    _HAS_GATEWAY = False

try:
    from agvision.core.runners.api import RunnerAPI  # thin facade (no direct DB in UI)
except Exception:
    RunnerAPI = None  # type: ignore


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
    UI background worker.

    Delegates the evaluation orchestration to the backend:
    - Prefer RunnerGateway (if available) for DB-aware orchestration.
    - Otherwise fall back to RunnerAPI().evaluate_yaml(...) for compatibility.

    The UI stays thin: no direct DB logic here.
    """

    def __init__(
        self,
        *,
        benchmark_yaml: Optional[str] = None,
        auto_model: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        cancel_token: Any | None = None,
        # legacy args (ignored but kept for API compatibility):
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

    def _log(self, msg: str) -> None:
        try:
            self.signals.message.emit(msg)
        except Exception:
            pass

    def run(self) -> None:
        self.signals.started.emit()
        self.signals.progress.emit(0)
        self._log("[EvalWorker] Starting evaluation…")

        try:
            if not self.benchmark_yaml:
                raise ValueError("EvalWorker: 'benchmark_yaml' is required.")

            if self.auto_model:
                self._log(
                    f"[EvalWorker] Model: path={self.auto_model.get('path', '?')}, "
                    f"format={self.auto_model.get('format', '?')}, "
                    f"arch={self.auto_model.get('arch', '?')}"
                )
            if self.overrides:
                self._log(f"[EvalWorker] Overrides: {self.overrides}")

            # --- Choose orchestration backend ---

            if _HAS_GATEWAY and RunnerGateway is not None:
                # Use business-layer gateway, stream logs into UI
                gw = RunnerGateway()
                payload = gw.evaluate_yaml(
                    benchmark_yaml=str(self.benchmark_yaml),
                    auto_model=self.auto_model or {},
                    model_name=self.model_name,
                    overrides=self.overrides or {},
                    cancel_token=self.cancel_token,
                    log_callback=self.signals.message.emit,
                )
            elif RunnerAPI is not None:
                # Fallback: old behavior using RunnerAPI facade
                api = RunnerAPI()
                payload = api.evaluate_yaml(
                    benchmark_yaml=str(self.benchmark_yaml),
                    auto_model=self.auto_model or {},
                    model_name=self.model_name,
                    overrides=self.overrides or {},
                    cancel_token=self.cancel_token,
                )
            else:
                raise ImportError("No RunnerGateway or RunnerAPI available for EvalWorker.")

            # --- Handle result / error ---

            if isinstance(payload, dict) and payload.get("error"):
                self.signals.error.emit(str(payload["error"]))

            self.signals.progress.emit(100)
            self.signals.result.emit(payload)
            self.signals.finished.emit(payload)

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})
