from __future__ import annotations
from typing import Any, Dict, Optional
import traceback

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal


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
        # YAML-driven inputs (YAML mode):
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
        """
        Construct EvalWorker in YAML mode only. For simplicity and
        consistency with the UI, 'dataset/config prebuilt' mode is dropped.
        """
        super().__init__()
        self.benchmark_yaml = benchmark_yaml
        self.auto_model = auto_model or {}
        self.model_name = model_name
        self.overrides = overrides or {}
        self.cancel_token = cancel_token

        self.signals = WorkerSignals()

    def run(self) -> None:
        """Entry point executed by QThreadPool."""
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

            # Log a concise summary (best-effort)
            try:
                self.signals.message.emit(
                    "[EvalWorker] Config → "
                    f"task={getattr(cfg, 'task', '?')}, "
                    f"benchmark={getattr(cfg, 'benchmark_name', '?')}, "
                    f"dataset.kind={_safe_get(cfg, 'dataset', 'kind', default='?')}, "
                    f"img_dir={_safe_get(cfg, 'dataset', 'img_dir', default='?')}, "
                    f"mask_dir/ann={_safe_get(cfg, 'dataset', 'mask_dir', default=_safe_get(cfg, 'dataset', 'ann_file', default='?'))}, "
                    f"metrics={list(_safe_get(cfg, 'eval', 'metrics', default=[]))}"
                )
            except Exception:
                pass

            # 2) Build dataset adapter
            dataset = build_dataset_adapter(cfg)

            # Optional adapter description
            try:
                desc = getattr(dataset, "describe", lambda: {})()
            except Exception:
                desc = {}
            if desc:
                self.signals.message.emit("[EvalWorker] Resolved paths:")
                for k, v in desc.items():
                    self.signals.message.emit(f"  {k}={v}")

            # Size check
            try:
                n = len(dataset)
            except Exception:
                n = -1
            self.signals.message.emit(f"[EvalWorker] Dataset size: {n} samples.")
            if n <= 0:
                raise RuntimeError("Dataset is empty. Check dataset paths / matching file names / COCO instances JSON.")

            # 3) Runner
            runner = get_runner(cfg.task)
            self.signals.message.emit(f"[EvalWorker] Using runner: {runner.__class__.__name__}")
            raw = runner.run(dataset, cfg, self.cancel_token)
            metrics, artifacts = _normalize_result(raw)

            # 4) Duration convenience
            if "duration" not in metrics and isinstance(artifacts, dict) and artifacts.get("runtime_sec") is not None:
                metrics = dict(metrics)
                try:
                    metrics["duration"] = float(artifacts["runtime_sec"])
                except Exception:
                    metrics["duration"] = artifacts["runtime_sec"]

            # 5) Persist run_config.json (best-effort)
            out_dir = (artifacts or {}).get("run_dir") or (artifacts or {}).get("out_dir")
            if out_dir:
                try:
                    (Path(out_dir) / "run_config.json").write_text(
                        cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg),
                        encoding="utf-8"
                    )
                    self.signals.message.emit(f"[EvalWorker] Saved run_config.json to: {Path(out_dir) / 'run_config.json'}")
                except Exception:
                    pass
            run_dir = str(out_dir) if out_dir else None
            run_id = (artifacts or {}).get("run_id")
            # Fallback: if not provided explicitly, infer from run_dir folder name.
            if not run_id and run_dir:
                try:
                    run_id = Path(run_dir).name
                except Exception:
                    run_id = None


            # 6) Compose a single payload for the UI
            requested_metrics = list(_safe_get(cfg, "eval", "metrics", default=[]))
            payload = {
                "task": str(getattr(getattr(cfg, "task", None), "value", getattr(cfg, "task", "Unknown"))),
                "benchmark": str(getattr(cfg, "benchmark_name", "")),
                "requested_metrics": requested_metrics,
                "metrics": metrics,
                "artifacts": artifacts or {},
                "meta": {
                    "model": _model_label(cfg),
                    "format": str(_safe_get(cfg, "model", "format", default="?")).lower(),
                    "arch": str(_safe_get(cfg, "model", "name", default="")) or str(_safe_get(cfg, "model", "arch", default="?")),
                    "duration": metrics.get("duration") or (artifacts or {}).get("runtime_sec"),
                },
                "run_id": run_id,
                "run_dir": run_dir,
            }


            # 7) Emit result and finished
            self.signals.result.emit(payload)
            self.signals.finished.emit(payload)

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})
