from __future__ import annotations
from typing import Any, Dict, Optional
import traceback

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal


# Facade (no direct DB in UI)
from agvision.core.runners.api import RunnerAPI


# ----------------------------- helpers -----------------------------

def _normalize_result(result: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Normalize Runner result to (metrics, artifacts)."""
    if isinstance(result, tuple) and len(result) == 2:
        return result[0] or {}, result[1] or {}
    if isinstance(result, dict):
        return result.get("metrics", {}) or {}, result.get("artifacts", {}) or {}
    metrics = getattr(result, "metrics", {}) or {}
    artifacts = getattr(result, "artifacts", {}) or {}
    return metrics, artifacts


def _safe_get(obj: Any, *path: str, default: Any = None) -> Any:
    """Nested getattr/get lookup with a default."""
    cur = obj
    for p in path:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(p, default if p == path[-1] else None)
        else:
            cur = getattr(cur, p, default if p == path[-1] else None)
    return cur if cur is not None else default


def _model_label(cfg: Any) -> str:
    """
    Produce a concise model label for the table.
    Tries: model.name → weights filename stem → '?'.
    """
    name = _safe_get(cfg, "model", "name", default=None)
    if name:
        return str(name)
    w = _safe_get(cfg, "model", "weights", default=None)
    try:
        return Path(str(w)).stem if w else "?"
    except Exception:
        return "?"

# ----------------------------- API -----------------------------
# ----------------------------- signals -----------------------------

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
        self.signals.progress.emit(0)  # progress: start at 0%
        self.signals.message.emit("[EvalWorker] Starting evaluation…")
        try:
            if not self.benchmark_yaml:
                raise ValueError("EvalWorker: YAML path is required.")

            self.signals.message.emit(f"[EvalWorker] Benchmark YAML: {self.benchmark_yaml}")
            if self.auto_model:
                model_path = self.auto_model.get("path", "?")
                model_format = self.auto_model.get("format", "?")
                self.signals.message.emit(f"[EvalWorker] Model: path={model_path}, format={model_format}")
            if self.overrides:
                self.signals.message.emit(f"[EvalWorker] Overrides: {self.overrides}")

            # RunnerGateway handles everything: config loading, dataset building, 
            # runner execution, DB persistence, and returns the payload
            # Pass log callback to forward logs to UI
            self.signals.message.emit("[EvalWorker] Calling RunnerAPI.evaluate_yaml()...")
            api = RunnerAPI(log_callback=self.signals.message.emit)
            payload = api.evaluate_yaml(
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
                n = int(len(dataset))
            except Exception:
                n = -1

            if n <= 0:
                try:
                    desc = getattr(dataset, "describe", lambda: {})() or {}
                    counts = (desc.get("counts") or {})
                    split = getattr(getattr(cfg, "dataset", None), "split", "val")
                    n = int(counts.get(str(split), 0))
                except Exception:
                    n = -1
            # ---- Make runners progress-aware (used for real, batch-based progress) ----
            # Build/merge cfg.eval.params safely (pydantic or dict-like)
            try:
                params = dict(getattr(getattr(cfg, "eval", None), "params", {}) or {})
            except Exception:
                params = {}

            # Derive a robust batch size (support 'batch_size' or legacy 'batch' keys)
            bs = 1
            try:
                # Prefer explicit batch_size under cfg.eval
                bs = int(_safe_get(cfg, "eval", "batch_size", default=1) or 1)
            except Exception:
                bs = 1
            if bs <= 0:
                bs = 1

            # Persist what runners need to emit trustworthy progress
            params["total_samples"] = int(max(n, 1))              # denominator for %
            params["batch_size"] = int(bs)                         # to compute total_batches
            params["signals"] = self.signals                       # UI channel to emit progress

            # Write back into cfg.eval.params (works for both pydantic and namespaces)
            try:
                # If cfg.eval exists and has 'params', update it
                if hasattr(cfg, "eval") and hasattr(cfg.eval, "params"):
                    cfg.eval.params = params
                else:
                    # Otherwise attach a 'params' attribute; most schemas will allow setting it
                    setattr(cfg.eval, "params", params)  # type: ignore[attr-defined]
            except Exception:
                # Best-effort fallback; in unlikely read-only cases we simply skip,
                # and runners will default to local heuristics.
                pass
            # ---- end runners progress-awareness block ----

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
            self.signals.progress.emit(100)  # progress: done
            # Log results
            task = payload.get("task", "?")
            benchmark = payload.get("benchmark", "?")
            metrics_keys = list(payload.get("metrics", {}).keys())
            self.signals.message.emit(f"[EvalWorker] Evaluation completed: task={task}, benchmark={benchmark}")
            self.signals.message.emit(f"[EvalWorker] Metrics: {metrics_keys}")
            
            # Emit payload to UI (MetricsTable)
            # RunnerGateway already handled all DB persistence and result processing
            self.signals.result.emit(payload)
            self.signals.finished.emit(payload)

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit({"cancelled": True, "error": tb})
