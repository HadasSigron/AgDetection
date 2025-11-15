from __future__ import annotations
from typing import Any, Dict, Optional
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
# Business-layer orchestration (DB, config, dataset, runner, persistence)
from agvision.core.runners.api import RunnerGateway  # ensure this points to the class shown below

class WorkerSignals(QObject):
    """
    Qt signals for the background evaluation job.

    started  : ()
    progress : (int,)
    message  : (str,)
    error    : (str,)
    result   : (object,)   # payload dict returned by the gateway
    finished : (object,)   # final payload (same shape as 'result')
    """
    started = pyqtSignal()
    progress = pyqtSignal(int)
    message = pyqtSignal(str)
    error = pyqtSignal(str)
    result = pyqtSignal(object)
    finished = pyqtSignal(object)


class EvalWorker(QRunnable):
    """
    Thin UI worker that delegates evaluation entirely to RunnerGateway.
    No DB, dataset, or runner logic is implemented here.
    """

    def __init__(
        self,
        *,
        benchmark_yaml: Optional[str] = None,
        auto_model: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        cancel_token: Any | None = None,
        task: Optional[str] = None,
        dataset: Any | None = None,
        config: Dict[str, Any] | Any | None = None,
    ) -> None:
        """
        Construct EvalWorker for YAML-driven evaluation.
        All heavy lifting is performed in RunnerGateway.evaluate_yaml().
        """
        super().__init__()
        self.benchmark_yaml = benchmark_yaml
        self.auto_model = auto_model or {}
        self.model_name = model_name
        self.overrides = overrides or {}
        self.cancel_token = cancel_token

        self.signals = WorkerSignals()

    def run(self) -> None:
        """Executed by QThreadPool."""
        self.signals.started.emit()
        self.signals.progress.emit(0)
        self.signals.message.emit("[EvalWorker] Starting evaluation…")
        try:
            if not self.benchmark_yaml:
                raise ValueError("EvalWorker: 'benchmark_yaml' is required.")

            if self.auto_model:
                self.signals.message.emit(
                    f"[EvalWorker] Model: path={self.auto_model.get('path','?')}, format={self.auto_model.get('format','?')}"
                )


            # --- Inject UI signals into overrides.eval.params so runners can emit progress ---
            overrides = dict(self.overrides or {})
            eval_cfg = dict(overrides.get("eval") or {})
            params = dict(eval_cfg.get("params") or {})
            # Pass the WorkerSignals instance down to the runners
            params["signals"] = self.signals
            eval_cfg["params"] = params
            overrides["eval"] = eval_cfg
            self.overrides = overrides
            
            if _HAS_GATEWAY and RunnerGateway is not None:
                # Delegate to the business layer; stream logs into the UI panel
                gw = RunnerGateway()
                payload = gw.evaluate_yaml(
                    benchmark_yaml=str(self.benchmark_yaml),
                    auto_model=self.auto_model,
                    model_name=self.model_name,
                    overrides=self.overrides,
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

            # Report gateway error (if any) without crashing the worker
            if isinstance(payload, dict) and payload.get("error"):
                self.signals.error.emit(str(payload["error"]))

            # Emit result and finish
            self.signals.progress.emit(100)
            self.signals.result.emit(payload)
            self.signals.finished.emit(payload)

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})
