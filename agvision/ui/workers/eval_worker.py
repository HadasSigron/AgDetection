# agvision/ui/workers/eval_worker.py
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
from pathlib import Path
import traceback
import time

# Qt (prefer PyQt6; allow PyQt5)
try:  # pragma: no cover
    from PyQt6.QtCore import QObject, QRunnable, pyqtSignal
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QObject, QRunnable, pyqtSignal

from agvision.core.datasets.factory import build_dataset_adapter
from agvision.core.runners.registry import get_runner
from agvision.ui.workers.eval_worker_merge import build_appconfig

# JSON-ability helpers (Path/Enum/etc.)
from agvision.core.utils.jsonify import to_jsonable

# DB (JOBS-first)
from agvision.core.db.client import DBClient, JobStatus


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


def _extract_enum_value(obj: Any) -> str:
    """Extract value from enum or convert to string."""
    if hasattr(obj, "value"):
        return str(obj.value)
    return str(obj)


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


# ------------------------------ worker ------------------------------

class EvalWorker(QRunnable):
    """
    QRunnable that executes a model evaluation on a background thread.
    Emits a SINGLE dict payload shaped for the UI (MetricsTable).
    Persists to DB **JOBS** (no RUNS).
    """

    def __init__(
        self,
        # YAML-driven inputs:
        benchmark_yaml: Optional[str] = None,
        auto_model: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,

        # Pre-built path (not used here):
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

    def run(self) -> None:
        self.signals.started.emit()
        self.signals.message.emit("[EvalWorker] Starting evaluation...")
        job_id: Optional[str] = None

        try:
            if self._mode != "yaml":
                raise ValueError("EvalWorker: YAML mode is required.")

            # 1) Build config from YAML (+auto-model/+overrides)
            cfg = build_appconfig(
                benchmark_yaml=str(self.benchmark_yaml),
                auto_model=(self.auto_model or None),
                model_name=(self.model_name or None),
                overrides=self.overrides,
            )

            # 2) Prefer IDs provided by UI/config, then resolve via DB only if missing
            model_uuid = _safe_get(cfg, "model", "id", default=None) \
                         or _safe_get(self.overrides, "model", "id", default=None)
            benchmark_uuid = getattr(cfg, "benchmark_id", None) \
                             or _safe_get(self.overrides, "benchmark", "id", default=None)

            # 3) Try connecting DB (for ID resolution + JOB persistence)
            try:
                db_client = DBClient()
            except Exception as e:
                db_client = None
                self.signals.message.emit(f"[EvalWorker] Warning: DB unavailable: {e}")

            # Only if still missing, resolve IDs from DB
            if db_client and not model_uuid:
                try:
                    model_path = _safe_get(cfg, "model", "weights", default=None) \
                                 or _safe_get(self.auto_model, "path", default=None)
                    if model_path and hasattr(db_client, "get_model_by_path"):
                        row = db_client.get_model_by_path(str(model_path))
                        if row and row.get("id"):
                            model_uuid = row["id"]
                    if not model_uuid:
                        mname = _safe_get(cfg, "model", "name", default=None)
                        if mname and hasattr(db_client, "get_model_by_name"):
                            row = db_client.get_model_by_name(str(mname))
                            if row and row.get("id"):
                                model_uuid = row["id"]
                except Exception as e:
                    self.signals.message.emit(f"[EvalWorker] Warning: model lookup failed: {e}")

            if db_client and not benchmark_uuid:
                try:
                    bname = getattr(cfg, "benchmark_name", None)
                    bdomain = str(getattr(getattr(cfg, "domain", None), "value",
                                   getattr(cfg, "domain", "")) or "fruit").lower()
                    if bname and hasattr(db_client, "get_benchmark_by_name_domain"):
                        brow = db_client.get_benchmark_by_name_domain(str(bname), bdomain)
                        if brow and brow.get("id"):
                            benchmark_uuid = brow["id"]
                except Exception as e:
                    self.signals.message.emit(f"[EvalWorker] Warning: benchmark lookup failed: {e}")

            can_persist_to_db = bool(db_client)
            if not benchmark_uuid:
                self.signals.message.emit("[EvalWorker] Warning: missing benchmark_id; job will NOT be saved to DB.")
                can_persist_to_db = False
            if not model_uuid:
                self.signals.message.emit("[EvalWorker] Warning: missing model_id; job will NOT be saved to DB.")
                can_persist_to_db = False

            # Log IDs before creating a job
            self.signals.message.emit(
                f"[EvalWorker] IDs → model_id={model_uuid}, benchmark_id={benchmark_uuid}"
            )

            # 4) Dataset
            dataset = build_dataset_adapter(cfg)

            # Adapter info
            desc = getattr(dataset, "describe", lambda: {})()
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

            # 5) Create JOB record (optional)
            if can_persist_to_db:
                try:
                    config_dict = cfg.model_dump() if hasattr(cfg, 'model_dump') else {}
                    # Optional: stable-ish run id seed
                    run_id_hint = f"{getattr(cfg,'task','?')}-{getattr(cfg,'benchmark_name','?')}-{int(time.time())}"
                    job_id = db_client.create_job(
                        model_id=model_uuid,
                        benchmark_id=benchmark_uuid,
                        config=to_jsonable(config_dict),
                        run_id_hint=run_id_hint,
                    )
                    self.signals.message.emit(f"[EvalWorker] Created job record (id: {job_id})")
                except Exception as e:
                    self.signals.message.emit(f"[EvalWorker] Warning: failed to create job in DB: {e}")
                    job_id = None  # continue without DB persistence

            # 6) Runner
            self.signals.message.emit(
                "[EvalWorker] Config → "
                f"task={getattr(cfg, 'task', '?')}, "
                f"benchmark={getattr(cfg, 'benchmark_name', '?')}, "
                f"dataset.kind={_safe_get(cfg, 'dataset', 'kind', default='?')}, "
                f"img_dir={_safe_get(cfg, 'dataset', 'img_dir', default='?')}, "
                f"mask_dir/ann={_safe_get(cfg, 'dataset', 'mask_dir', default=_safe_get(cfg, 'dataset', 'ann_file', default='?'))}, "
                f"metrics={list(_safe_get(cfg, 'eval', 'metrics', default=[]))}"
            )
            runner = get_runner(cfg.task)
            self.signals.message.emit(f"[EvalWorker] Using runner: {runner.__class__.__name__}")
            raw = runner.run(dataset, cfg, getattr(self, "cancel_token", None))
            metrics, artifacts = _normalize_result(raw)

            # 7) Local artifacts directory
            ts = int(getattr(cfg, 'created_at', 0) or time.time())
            out_dir = Path("runs") / str(cfg.task) / str(cfg.benchmark_name) / f"{ts:d}"
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self.signals.message.emit(f"[EvalWorker] Warning: cannot create out_dir {out_dir}: {e}")

            # Save config next to artifacts (best effort)
            try:
                (out_dir / "run_config.json").write_text(
                    cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg),
                    encoding="utf-8"
                )
            except Exception as e:
                self.signals.message.emit(f"[EvalWorker] Warning: failed writing run_config.json to {out_dir}: {e}")

            # Derive runtime
            runtime_sec = artifacts.get("runtime_sec")
            if runtime_sec is None and "duration" in metrics:
                try:
                    runtime_sec = float(metrics["duration"])
                except Exception:
                    runtime_sec = metrics["duration"]

            # Ensure 'duration' in metrics for UI & DB
            try:
                if "duration" not in metrics and isinstance(artifacts, dict) and artifacts.get("runtime_sec") is not None:
                    metrics = dict(metrics)
                    try:
                        metrics["duration"] = float(artifacts["runtime_sec"])
                    except Exception:
                        metrics["duration"] = artifacts["runtime_sec"]
            except Exception as e:
                self.signals.message.emit(f"[EvalWorker] Warning: Failed to add duration to metrics: {e}")

            # 8) If runner returned its own output dir, save config there too
            runner_out_dir = (artifacts or {}).get("run_dir") or (artifacts or {}).get("out_dir")
            if runner_out_dir:
                try:
                    (Path(runner_out_dir) / "run_config.json").write_text(
                        cfg.model_dump_json(indent=2) if hasattr(cfg, "model_dump_json") else str(cfg),
                        encoding="utf-8"
                    )
                    self.signals.message.emit(
                        f"[EvalWorker] Saved run_config.json to runner dir: {Path(runner_out_dir) / 'run_config.json'}"
                    )
                except Exception as e:
                    self.signals.message.emit(f"[EvalWorker] Warning: failed writing run_config.json to runner dir: {e}")

            # 9) Persist results to DB → JOBS
            if job_id is not None and db_client:
                try:
                    # Save artifacts directory as an artifact row (optional, idempotent by UNIQUE(job_id,name))
                    try:
                        db_client.create_artifact(
                            job_id,
                            name="run_dir",
                            type="folder",
                            path=str(out_dir),
                            metadata={"runner_out_dir": str(runner_out_dir) if runner_out_dir else None},
                        )
                    except Exception as e:
                        self.signals.message.emit(f"[EvalWorker] Warning: failed to upsert artifact: {e}")

                    # Save final metrics (status=completed)
                    self.signals.message.emit(
                        f"[EvalWorker] Saving results to jobs: metric_keys={list(metrics.keys())}"
                    )
                    db_client.save_job_results(
                        job_id=job_id,
                        metrics=to_jsonable(metrics),
                        status=JobStatus.COMPLETED.value
                    )
                    self.signals.message.emit(f"[EvalWorker] Results saved to database (job_id: {job_id})")
                except Exception as e:
                    self.signals.message.emit(f"[EvalWorker] Warning: failed to save results to jobs: {e}")

            # 10) Emit payload to UI (MetricsTable)
            requested_metrics = list(_safe_get(cfg, "eval", "metrics", default=[]))
            payload = {
                "task": str(getattr(getattr(cfg, "task", None), "value", getattr(cfg, "task", "Unknown"))),
                "benchmark": str(getattr(cfg, "benchmark_name", "")),
                "requested_metrics": requested_metrics,
                "metrics": metrics,
                "artifacts": artifacts or {},
                "meta": {
                    "model": _model_label(cfg),
                    "format": _extract_enum_value(_safe_get(cfg, "model", "format", default="?")).lower(),
                    "arch": str(_safe_get(cfg, "model", "name", default="")) or str(_safe_get(cfg, "model", "arch", default="?")),
                    "duration": metrics.get("duration") or (artifacts or {}).get("runtime_sec"),
                },
            }

            self.signals.result.emit(payload)
            self.signals.finished.emit(payload)

        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            # If we already created a job, mark it failed
            try:
                if job_id and 'db_client' in locals() and db_client:
                    db_client.update_job_status(job_id, JobStatus.FAILED.value, error_message=tb)
            except Exception:
                pass
            self.signals.finished.emit({"cancelled": True, "error": tb})
