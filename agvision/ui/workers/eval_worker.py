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
    auto_model: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    cancel_token: Any | None = None,
) -> Dict[str, Any]:
    """
    Minimal end-to-end execution:
      YAML -> AppConfig -> Dataset Adapter -> Runner.run()
    Returns dict with 'task', 'benchmark', 'metrics', 'artifacts'.
    """
    cfg = build_appconfig(
        benchmark_yaml=benchmark_yaml,
        auto_model=auto_model,
        model_name=model_name,
        overrides=overrides,
    )

    dataset = build_dataset_adapter(cfg)
    runner = get_runner(cfg.task)
    result = runner.run(dataset, cfg, cancel_token)

    out_dir = result.get("artifacts", {}).get("run_dir") or result.get("artifacts", {}).get("out_dir")
    if out_dir:
        out_path = Path(out_dir) / "run_config.json"
        try:
            cfg_json = cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg)
            out_path.write_text(cfg_json, encoding="utf-8")
        except Exception:
            pass

    # Normalize and attach task/benchmark for callers that need to switch UI columns
    metrics = result.get("metrics", {}) if isinstance(result, dict) else {}
    payload = {
        "task": getattr(getattr(cfg, "task", None), "value", str(getattr(cfg, "task", ""))).capitalize(),
        "benchmark": getattr(cfg, "benchmark_name", ""),
        "metrics": metrics,
        "artifacts": result.get("artifacts", {}) if isinstance(result, dict) else {},
    }
    return payload


class WorkerSignals(QObject):
    """
    Qt signals for long-running evaluation jobs.

    Signals
    -------
    started : ()
    progress : (int,)
    message : (str,)
    error : (str,)
    result : (object,)
    finished : (object,)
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
    Emits 'task' and 'benchmark' together with 'metrics' and 'artifacts'.
    """

    def __init__(
        self,
        # Path-driven inputs:
        benchmark_yaml: Optional[str] = None,
        auto_model: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,

        # Or pre-built inputs (not used in YAML-mode here):
        task: Optional[str] = None,
        dataset: Any | None = None,
        config: Dict[str, Any] | Any | None = None,

        # Cancellation:
        cancel_token: Any | None = None,
    ) -> None:
        super().__init__()
        self._mode = "yaml" if benchmark_yaml else "prebuilt"
        self.benchmark_yaml = benchmark_yaml
        self.auto_model = auto_model or {}
        self.model_name = model_name
        self.overrides = overrides or {}

        self.task = task
        self.dataset = dataset
        self.config = config

        self.cancel_token = cancel_token
        self.signals = WorkerSignals()

    # -------------------------- helpers --------------------------
    @staticmethod
    def _normalize_result(result: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Normalize Runner result to (metrics, artifacts)."""
        if isinstance(result, tuple) and len(result) == 2:
            return result[0] or {}, result[1] or {}
        if isinstance(result, dict):
            return result.get("metrics", {}) or {}, result.get("artifacts", {}) or {}
        metrics = getattr(result, "metrics", {}) or {}
        artifacts = getattr(result, "artifacts", {}) or {}
        return metrics, artifacts

    # ---------- run ----------
    def run(self) -> None:
        self.signals.started.emit()
        self.signals.message.emit("[EvalWorker] Starting evaluation...")
        try:
            # --- build final AppConfig ---
            if getattr(self, "_mode", "yaml") != "yaml":
                raise ValueError("EvalWorker: YAML mode is required.")
            cfg = build_appconfig(
                benchmark_yaml=str(self.benchmark_yaml),
                auto_model=(self.auto_model or None),
                model_name=(self.model_name or None),
                overrides=self.overrides,
            )

            # minimal logging
            try:
                self.signals.message.emit(
                    "[EvalWorker] Config → "
                    f"task={getattr(cfg, 'task', '?')}, "
                    f"benchmark={getattr(cfg, 'benchmark_name', '?')}, "
                    f"dataset.kind={getattr(cfg.dataset, 'kind', '?')}, "
                    f"img_dir={getattr(cfg.dataset, 'img_dir', '?')}, "
                    f"mask_dir/ann={getattr(cfg.dataset, 'mask_dir', getattr(cfg.dataset, 'ann_file', '?'))}, "
                    f"metrics={list(getattr(cfg.eval, 'metrics', []))}"
                )
            except Exception:
                pass

            # --- dataset ---
            dataset = build_dataset_adapter(cfg)
            n = len(dataset) if hasattr(dataset, "__len__") else 0
            self.signals.message.emit(f"[EvalWorker] Dataset size: {n} samples.")

            # --- run ---
            runner = get_runner(cfg.task)
            self.signals.message.emit(f"[EvalWorker] Using runner: {runner.__class__.__name__}")
            raw = runner.run(dataset, cfg, getattr(self, "cancel_token", None))

            metrics, artifacts = self._normalize_result(raw)

            # add 'duration' for the table
            m = dict(metrics or {})
            if "duration" not in m and artifacts.get("runtime_sec"):
                m["duration"] = str(artifacts["runtime_sec"])

            # persist run_config.json (best-effort)
            out_dir = artifacts.get("run_dir") or artifacts.get("out_dir")
            if out_dir:
                try:
                    (Path(out_dir) / "run_config.json").write_text(
                        cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg),
                        encoding="utf-8"
                    )
                    self.signals.message.emit(f"[EvalWorker] Saved run_config.json to: {Path(out_dir) / 'run_config.json'}")
                except Exception:
                    pass

            payload = {
                "task": getattr(getattr(cfg, "task", None), "value", str(getattr(cfg, "task", "Unknown"))),
                "metrics": m,
                "artifacts": artifacts,
                # model meta is optional; the UI can override from state if needed
            }
            self.signals.result.emit(payload)
            self.signals.finished.emit(payload)

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})
