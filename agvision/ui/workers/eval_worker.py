# ui/workers/eval_worker.py
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import traceback

# Qt compatibility: prefer PyQt6, fallback to PyQt5
try:
    from PyQt6.QtCore import QObject, QRunnable, pyqtSignal  # type: ignore
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QObject, QRunnable, pyqtSignal  # type: ignore

from pathlib import Path
from core.datasets.factory import build_dataset_adapter
from core.runners.registry import get_runner
from ui.workers.eval_worker_merge import build_appconfig


def run_once(
    benchmark_yaml: str,
    model_name: str,
    overrides: Optional[Dict[str, Any]] = None,
    cancel_token: Any | None = None,
) -> Dict[str, Any]:
    """
    Minimal end-to-end execution:
      YAML -> AppConfig -> Dataset Adapter -> Runner.run()

    Inputs
    ------
    benchmark_yaml : str
        Path to the benchmark YAML (required).
    model_name : str
        Name of the script plugin under models/<name>.py (required).
    overrides : Dict[str, Any] | None
        Optional shallow dict to tweak 'eval', 'model', 'dataset', or 'paths'.
    cancel_token : Any | None
        Optional cooperative cancel object exposing .is_set().

    Returns
    -------
    Dict[str, Any]
        {
          'metrics': {...},
          'artifacts': {...}   # e.g., predictions.json, run_dir, etc.
        }

    Notes
    -----
    * Synchronous helper; run from a background thread if needed.
    * The runner and adapters are AppConfig-native and require no UI-specific knowledge.
    """
    # 1) Build a strongly-typed AppConfig (forces model.format='script')
    cfg = build_appconfig(benchmark_yaml=benchmark_yaml, model_name=model_name, overrides=overrides)

    # 2) Construct the dataset adapter from cfg.dataset.kind
    dataset = build_dataset_adapter(cfg)

    # 3) Pick the runner by cfg.task (enum- or string-friendly)
    runner = get_runner(cfg.task)

    # 4) Run and collect result
    result = runner.run(dataset, cfg, cancel_token)

    # 5) Persist the exact config used next to the artifacts (best-effort)
    out_dir = result.get("artifacts", {}).get("run_dir") or result.get("artifacts", {}).get("out_dir")
    if out_dir:
        out_path = Path(out_dir) / "run_config.json"
        try:
            # AppConfig is a pydantic/dataclass-like model; prefer its JSON dump if available
            cfg_json = cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg)
            out_path.write_text(cfg_json, encoding="utf-8")
        except Exception:
            # Never fail the run just because of config persistence
            pass

    return result


class WorkerSignals(QObject):
    """
    Qt signals for long-running evaluation jobs.

    Signals
    -------
    started : ()
        Emitted right before the job starts.
    progress : (int,)
        Optional progress percentage [0..100].
    message : (str,)
        Free-form log/diagnostic message.
    error : (str,)
        Full traceback string on failure.
    result : (object,)
        The job result object (metrics/artifacts).
    finished : (object,)
        Terminal signal with a summary dict (e.g., cancelled/metrics/artifacts).
    """
    started = pyqtSignal()
    progress = pyqtSignal(int)
    message = pyqtSignal(str)
    error = pyqtSignal(str)
    result = pyqtSignal(object)
    finished = pyqtSignal(object)


class EvalWorker(QRunnable):
    """
    QRunnable that executes a model evaluation on a background thread.

    You can initialize it in two equivalent ways:

    1) YAML-based pipeline (recommended for the UI):
        EvalWorker(
            benchmark_yaml="configs/benchmarks/your_benchmark.yaml",
            model_name="my_model_script",
            overrides={"eval": {"batch_size": 8}},
            cancel_token=token,
        )

    2) Pre-built dataset/config (if you already have them):
        EvalWorker(
            task="Classification",
            dataset=dataset_adapter,
            config=app_config_object,
            cancel_token=token,
        )

    The worker emits Qt signals:
    - started, progress, message, error, result, finished
    """

    def __init__(
        self,
        # Path-driven inputs:
        benchmark_yaml: Optional[str] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,

        # Or pre-built inputs:
        task: Optional[str] = None,
        dataset: Any | None = None,
        config: Dict[str, Any] | Any | None = None,

        # Cancellation:
        cancel_token: Any | None = None,
    ) -> None:
        super().__init__()
        self._mode = "yaml" if benchmark_yaml and model_name else "prebuilt"
        self.benchmark_yaml = benchmark_yaml
        self.model_name = model_name
        self.overrides = overrides or {}

        self.task = task
        self.dataset = dataset
        self.config = config

        self.cancel_token = cancel_token
        self.signals = WorkerSignals()

    # -------------------------- helpers --------------------------

    def _is_cancelled(self) -> bool:
        """Best-effort cancellation check supporting different token shapes."""
        try:
            if hasattr(self.cancel_token, "is_set"):
                return bool(self.cancel_token.is_set())
            return bool(self.cancel_token)
        except Exception:
            return bool(self.cancel_token)

    @staticmethod
    def _normalize_result(result: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Normalize Runner result to (metrics, artifacts)."""
        # tuple: (metrics, artifacts)
        if isinstance(result, tuple) and len(result) == 2:
            return result[0] or {}, result[1] or {}
        # dict: {"metrics": ..., "artifacts": ...}
        if isinstance(result, dict):
            return result.get("metrics", {}) or {}, result.get("artifacts", {}) or {}
        # object with attributes
        metrics = getattr(result, "metrics", {}) or {}
        artifacts = getattr(result, "artifacts", {}) or {}
        return metrics, artifacts

    # --------------------------- run ---------------------------

    def run(self) -> None:  # executed on a worker thread
        self.signals.started.emit()
        self.signals.message.emit("[EvalWorker] Starting evaluation...")
        try:
            if self._is_cancelled():
                self.signals.message.emit("[EvalWorker] Cancelled before start.")
                self.signals.finished.emit({"cancelled": True, "metrics": {}, "artifacts": {}})
                return

            if self._mode == "yaml":
                # Path-driven pipeline (YAML -> AppConfig -> Dataset -> Runner)
                raw_result = run_once(
                    benchmark_yaml=str(self.benchmark_yaml),
                    model_name=str(self.model_name),
                    overrides=self.overrides,
                    cancel_token=self.cancel_token,
                )
            else:
                # Pre-built dataset/config pipeline (Runner only)
                if not self.task or self.dataset is None or self.config is None:
                    raise ValueError(
                        "EvalWorker in 'prebuilt' mode requires task, dataset, and config."
                    )
                runner = get_runner(self.task)
                raw_result = runner.run(self.dataset, self.config, self.cancel_token)

            metrics, artifacts = self._normalize_result(raw_result)
            self.signals.result.emit({"metrics": metrics, "artifacts": artifacts})
            self.signals.finished.emit({"cancelled": False, "metrics": metrics, "artifacts": artifacts})
        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})


__all__ = ["EvalWorker", "WorkerSignals", "run_once"]
