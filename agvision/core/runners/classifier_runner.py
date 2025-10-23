# core/runners/classifier_runner.py
from __future__ import annotations

import json
import os
import time
import tempfile
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Optional: remove if unused
from core.models.onnx_classifier import OnnxClassifier  # noqa: F401

# MinIO high-level helpers (model one-time registration + artifacts upload)
from core.io.minio_integration import (
    ensure_model_registered_once,
    upload_run_artifacts,
)

from core.eval.incremental import (
    PredictionsWriter, ResumeContext, discover_done_ids,
    mark_done_local, mark_done_s3,
    compute_config_signature, should_disable_resume, write_config_signature,
)
from core.eval.incremental_core import run_incremental

# S3-compat storage service (task-specified API)
from core.io.storage_service import upload_file, download_file, list_objects

from core.runners.base import BaseRunner
from core.config.schema import AppConfig, ModelFormat
from core.models.registry import load_classifier
from core.types.runner_result import RunnerResult, ensure_runner_result
from core.metrics.classification import compute_metrics_from_config
from core.eval.reporter import save_summary  # <-- for report.csv

try:
    from core.convert.manager import ModelConverter
except Exception:
    ModelConverter = None  # graceful fallback if conversion manager missing


# ------------------------------- helpers --------------------------------------

def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check. Supports tokens with .is_set() or truthy flags."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """
    Normalized access over dataset adapters.

    Expected per-sample keys (classification):
      { "id": int, "path": str, "label": int }
    """
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    return iter(dataset)

###אין להדס
def _safe_str(x: object) -> str:
    """
    Convert enums / objects to a clean string for path segments.
    - If x has `.value`, use it; else use str(x).
    - Strip/replace path-unfriendly characters.
    """
    try:
        val = getattr(x, "value", x)
    except Exception:
        val = x
    s = str(val)
    return s.replace(os.sep, "_").replace(":", "_").strip()

###אין להדס

def _task_name(_: AppConfig) -> str:
    return "Classification"

###אין להדס

def _resolve_domain(cfg: AppConfig) -> str:
    if hasattr(cfg, "domain") and cfg.domain is not None:
        return _safe_str(cfg.domain)
    if hasattr(cfg, "benchmark") and getattr(cfg.benchmark, "domain", None) is not None:
        return _safe_str(cfg.benchmark.domain)
    return "default"

###אין להדס

def _resolve_benchmark(cfg: AppConfig) -> str:
    for key in ("benchmark_id", "benchmark_name"):
        if hasattr(cfg, key) and getattr(cfg, key):
            return _safe_str(getattr(cfg, key))
    if hasattr(cfg, "benchmark"):
        for key in ("id", "name"):
            if hasattr(cfg.benchmark, key) and getattr(cfg.benchmark, key):
                return _safe_str(getattr(cfg.benchmark, key))
    return "benchmark"
###אין להדס


def _build_s3_artifacts_prefix(cfg: AppConfig, out_dir: Path) -> str:
    """
    Build the canonical S3 prefix for this run's artifacts, matching upload_run_artifacts():
      <ARTIFACTS_PREFIX>/<Task>/<Domain>/<Benchmark>/<timestamp>/
    """
    base = os.getenv("ARTIFACTS_PREFIX", "agvision").rstrip("/")
    task = _task_name(cfg)
    domain = _resolve_domain(cfg)
    bench = _resolve_benchmark(cfg)
    ts = out_dir.name
    return f"{base}/{task}/{domain}/{bench}/{ts}"

###אין להדס

def _runs_root(cfg: AppConfig) -> Path:
    try:
        root = getattr(getattr(cfg, "outputs", None), "root_dir", None)
        if root:
            return Path(str(root))
    except Exception:
        pass
    try:
        root = getattr(getattr(cfg, "paths", None), "runs_root", None)
        if root:
            return Path(str(root))
    except Exception:
        pass
    return Path("runs")

###אין להדס

def _out_dir(cfg: AppConfig) -> Path:
    """
    Create: runs/<Task>/<Domain>/<Benchmark>/<YYYYmmdd_HHMMSS>/
    If cfg.eval.params['out_dir'] is provided, use it as-is.
    """
    params = getattr(cfg.eval, "params", {}) if hasattr(cfg, "eval") else {}
    user_out = params.get("out_dir")
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p

    root = _runs_root(cfg)
    out = (
        root
        / _task_name(cfg)
        / _resolve_domain(cfg)
        / _resolve_benchmark(cfg)
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    out.mkdir(parents=True, exist_ok=True)
    return out


def _dynamic_import(script_path: Path) -> Any:
    """
    Import a Python module from a filesystem path (no package install required).

    The module is expected to expose a callable entrypoint (default: 'build')
    that returns a classifier object implementing either:
      - predict_batch(paths: List[str]) -> tuple[List[int], Optional[List[List[float]]]]
      - predict(path: str) -> int
    """
    sp = script_path.resolve()
    if not sp.exists():
        raise FileNotFoundError(f"Script plugin not found: {sp}")
    spec = importlib.util.spec_from_file_location(sp.stem, sp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for: {sp}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[assignment]
    return module


def _build_classifier_from_script(cfg: AppConfig) -> Any:
    """
    Build a classifier from a user script.

    Lookup order:
      - cfg.model.extra['script_path']
      - models/<cfg.model.name>.py

    Entrypoint name:
      - cfg.model.extra['entrypoint'] or 'build'
    """
    extra = dict(cfg.model.extra or {})
    entry_name = str(extra.get("entrypoint", "build"))
    script_path = Path(str(extra["script_path"])) if extra.get("script_path") else (Path("models") / f"{cfg.model.name}.py")

    module = _dynamic_import(script_path)
    if not hasattr(module, entry_name):
        raise AttributeError(
            f"Entrypoint '{entry_name}' not found in {script_path}. "
            f"Expected a callable that returns a model."
        )
    return getattr(module, entry_name)(cfg)


def _load_classifier(cfg: AppConfig) -> Any:
    """
    Backwards-compatible loader that uses registry loaders (no ONNX conversion).
    Kept for compatibility; newer flow uses _load_classifier_with_onnx.
    """
    fmt = cfg.model.format

    if fmt == ModelFormat.script:
        return _build_classifier_from_script(cfg)

    # Registry-backed loaders (e.g. '.onnx' -> core.models.onnx_classifier.OnnxClassifier)
    weights = (getattr(cfg.model, "weights", None) or cfg.model.path)
    weights = Path(str(weights)).as_posix()

    device = (getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu")
    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 224)) or 224)

    params = dict(getattr(cfg.eval, "params", {}) or {})
    extra = dict(getattr(cfg.model, "extra", {}) or {})
    mean = tuple(extra.get("mean", params.get("mean", (0.485, 0.456, 0.406))))
    std = tuple(extra.get("std", params.get("std", (0.229, 0.224, 0.225))))
    return_probs = bool(extra.get("return_probs", params.get("return_probs", True)))

    return load_classifier({
        "model_path": weights,
        "device": device,
        "imgsz": imgsz,
        "mean": mean,
        "std":  std,
        "return_probs": return_probs,
    })

###אין להדס


def _load_classifier_with_onnx(cfg: AppConfig) -> Any:
    """
    ONNX-aware loader: prefer producing/using ONNX artifact via ModelConverter.

    Behaviour:
      - If cfg.model.format == ModelFormat.script -> dynamic script loader.
      - Try ModelConverter.ensure_onnx(...) with explicit task and flags from cfg.model.extra / cfg.eval.params.
      - If conversion yields an ONNX file -> load classifier via registry with the ONNX path.
      - Else fallback to registry loader with the original weights path.
    """
    # 1) script plugin (unchanged)
    if cfg.model.format == ModelFormat.script:
        return _build_classifier_from_script(cfg)

    # Resolve weights/path (support both 'weights' and 'path')
    weights_obj = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    if weights_obj is None:
        raise ValueError("Model weights/path not specified in cfg.model (weights/path).")
    weights = Path(str(weights_obj)).expanduser().resolve()

    # Device (support 'auto' best-effort)
    device_raw = getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu"
    try:
        import torch
        if str(device_raw).lower() == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            device = str(device_raw)
    except Exception:
        device = str(device_raw)

    # imgsz + normalization + return_probs (same logic as _load_classifier)
    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 224)) or 224)
    params = getattr(cfg.eval, "params", {}) or {}
    extra = getattr(cfg.model, "extra", {}) or {}
    mean = tuple(extra.get("mean", params.get("mean", (0.485, 0.456, 0.406))))
    std = tuple(extra.get("std", params.get("std", (0.229, 0.224, 0.225))))
    return_probs = bool(extra.get("return_probs", params.get("return_probs", True)))

    # Try ModelConverter if available
    if ModelConverter is not None:
        try:
            from inspect import signature

            conv = ModelConverter()
            extra = getattr(cfg.model, "extra", {}) or {}
            params_cfg = getattr(cfg.eval, "params", {}) or {}

            candidate_kwargs = {
                "imgsz": imgsz,
                "opset": extra.get("opset", params_cfg.get("opset", None)),
                "simplify": bool(extra.get("simplify", params_cfg.get("simplify", True))),
                "dynamic": bool(extra.get("dynamic", params_cfg.get("dynamic", False))),
                "trusted": bool(extra.get("trusted", params_cfg.get("trusted", False))),
                "task": str(extra.get("task", params_cfg.get("task", "classify"))),
                "arch": str(extra.get("arch", params_cfg.get("arch", "resnet18"))),
            }

            sig = signature(conv.ensure_onnx)
            allowed = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
            report = conv.ensure_onnx(weights, **allowed)

            if report.success and report.onnx:
                return load_classifier({
                    "model_path": str(Path(report.onnx).as_posix()),
                    "device": device,
                    "imgsz": imgsz,
                    "mean": mean,
                    "std": std,
                    "return_probs": return_probs,
                })
            else:
                raise RuntimeError("ONNX conversion reported failure.")

        except Exception:
            # non-fatal, fall back to original weights
            pass

    # Final fallback: ask registry to load original weights path
    return load_classifier({
        "model_path": str(weights.as_posix()),
        "device": device,
        "imgsz": imgsz,
        "mean": mean,
        "std": std,
        "return_probs": return_probs,
    })

###אין להדס

def _resolve_run_id(out_dir: Path) -> str:
    """
    Derive a stable run_id from ENV or use the output directory leaf (timestamp).
    """
    return os.getenv("RUN_ID") or out_dir.name


# ---------- S3 resume helpers (existence check + completion marker) ----------

###אין להדס

def _overlay_key(run_id: str, batch_id: str | int, image_id: str | int) -> str:
    """Return the canonical overlay key for a sample completion marker."""
    return f"artifacts/{run_id}/{batch_id}/overlay_{int(image_id)}.png"

###אין להדס

def _is_sample_done(art_bucket: str, run_id: str, batch_id: int, image_id: int) -> bool:
    """Check if a sample is already processed (exists in S3)."""
    prefix = _overlay_key(run_id, batch_id, image_id)
    try:
        keys = list_objects(art_bucket, prefix) or []
    except Exception:
        keys = []
    return any(k == prefix for k in keys) or bool(keys)  # support backends that return exact match or prefix list

###אין להדס

def _mark_sample_done_placeholder(art_bucket: str, run_id: str, batch_id: int, image_id: int) -> None:
    """
    Upload a zero-byte placeholder to mark a sample as completed.
    If you generate a real overlay image, upload that instead to the same key.
    """
    key = _overlay_key(run_id, batch_id, image_id)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
        # create empty file
        open(tmp_path, "wb").close()
        upload_file(art_bucket, key, tmp_path)
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

###אין להדס

def _list_completed_image_ids(run_id: str) -> set[int]:
    """
    Enable resume by scanning already-uploaded overlays:
      artifacts/{run_id}/{batch_id}/overlay_{image_id}.png
    """
    try:
        keys = list_objects(os.getenv("ARTIFACTS_BUCKET", "artifacts"), f"artifacts/{run_id}/")
    except Exception:
        return set()
    done: set[int] = set()
    for k in keys:
        name = k.rsplit("/", 1)[-1]
        if name.startswith("overlay_") and name.endswith(".png"):
            mid = name[len("overlay_"):-len(".png")]
            if mid.isdigit():
                done.add(int(mid))
    return done


# --------------------------------- runner --------------------------------------

class ClassifierRunner(BaseRunner):
    """
    AppConfig-native classification runner.

    Modes:
        (A) Eval-only:
          If cfg.eval.params['predictions_json'] is provided, load predictions and
          compute metrics without running inference.
        (B) Inference:
          Otherwise, build a model by cfg.model.format and run batched inference.

    Outputs:
      - metrics: accuracy / precision / recall / f1 (see compute_metrics_from_config)
      - artifacts:
          * predictions_json        (per-sample predictions [+ optional probs])
          * runtime_sec             (wall-clock runtime as a string)
          * run_dir                 (output directory created for this run)
          * run_id                  (timestamp leaf; used by UI one-click download)

    Storage integration:
      - Optional one-time model registration to S3 (idempotent).
      - In-run partial uploads (completion markers) to support resume.
      - Post-run upload of metrics.json + report.csv to metrics/{run_id}/...
      - Optional upload of the entire run directory to artifacts/... (for convenience).
      - Resume support by skipping samples that already have uploaded overlays.
    """
    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0 = time.time()
        out_dir = _out_dir(cfg)
        metrics_bucket = os.getenv("METRICS_BUCKET", "metrics")

        # (Optional) Pre-run: fetch model weights to local cache and one-time register the model in MinIO.
        try:
            model_name = getattr(cfg.model, "name", None)
            model_ver = getattr(cfg.model, "version", None)
            local_w = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
            if model_name and model_ver and local_w:
                key = f"models/{model_name}/{model_ver}/model.onnx"
                download_file(os.getenv("MODEL_BUCKET", "models"), key, Path(str(local_w)), skip_if_exists=True)
            if local_w:
                lw = Path(str(local_w)).expanduser().resolve()
                name_hint = getattr(cfg, "benchmark_name", None) or _resolve_benchmark(cfg)
                ensure_model_registered_once(lw, name_hint=name_hint)
        except Exception as e:
            print(f"[WARN] pre-run model ops skipped: {e}")

        # (A) Eval-only: compute metrics from an existing predictions JSON
        pred_json_path = getattr(getattr(cfg, "eval", None), "params", {}).get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]
            probs_list = [p.get("probs") for p in preds]
            probs = probs_list if probs_list and all(isinstance(pr, list) and pr for pr in probs_list) else None

            avg = str(getattr(getattr(cfg, "eval", None), "params", {}).get("average", "macro"))
            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])
            strict = bool(getattr(getattr(cfg, "eval", None), "params", {}).get("metrics_strict", True))

            metrics = compute_metrics_from_config(y_true, y_pred, probs=probs, requested=requested, average=avg, strict=strict)

            # Save + upload metrics artifacts
            (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
            save_summary(
                out_dir,
                metrics,
                {"task": "classification", "domain": getattr(cfg, "domain", "unknown"), "benchmark": getattr(cfg, "benchmark_name", "")},
            )
            try:
                rid = _resolve_run_id(out_dir)
                upload_file(metrics_bucket, f"metrics/{rid}/metrics.json", out_dir / "metrics.json")
                upload_file(metrics_bucket, f"metrics/{rid}/report.csv", out_dir / "report.csv")
            except Exception as e:
                print(f"[WARN] metrics/report upload failed: {e}")

            self._maybe_upload_artifacts(cfg, out_dir)

            return ensure_runner_result(
                {
                    "metrics": metrics,
                    "artifacts": {
                        "predictions_json": str(pred_json_path),
                        "runtime_sec": f"{time.time() - t0:.3f}",
                        "run_dir": str(out_dir),
                        "run_id": _resolve_run_id(out_dir),
                    },
                }
            )

        # (B) Incremental inference via incremental_core
        model = _load_classifier_with_onnx(cfg)
        bs = int(getattr(getattr(cfg, "eval", None), "batch_size", 16) or 16)

        def infer_batch(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            """
            Batch inference function passed into incremental_core.run_incremental.

            Input  : list of samples, each with fields: 'path' (str), 'label' (int), and optionally 'id'.
            Output : list of JSON-serializable dicts, one per input, with:
                     { "id", "path", "label", "pred", "probs?" }
            """
            paths = [str(s["path"]) for s in samples]
            # Prefer a vectorized API; fallback to per-sample predict
            out = model.predict_batch(paths) if hasattr(model, "predict_batch") else [int(model.predict(p)) for p in paths]  # type: ignore

            if isinstance(out, tuple) and len(out) == 2:
                preds, probs = out
            else:
                preds, probs = list(out), None

            if probs is None:
                probs = [None] * len(samples)

            # IMPORTANT: we keep 'path' as the unique key (sample_id_key="path")
            return [
                {
                    "id": int(s.get("id", 0)) if isinstance(s.get("id", 0), (int, float, str)) else 0,
                    "path": str(s["path"]),
                    "label": int(s["label"]),
                    "pred": int(pr),
                    "probs": (pb if pb is not None and (not isinstance(pb, list) or len(pb) > 0) else None),
                }
                for s, pr, pb in zip(samples, preds, probs)
            ]

        # Allow resuming a specific run if provided
        resume_run_id = (getattr(getattr(cfg, "eval", None), "params", {}) or {}).get("resume_run_id")
        if resume_run_id is not None:
            try:
                resume_run_id = int(resume_run_id)
            except Exception:
                resume_run_id = None

        # Run the incremental engine (DB + cache + atomic predictions writer)
        result = run_incremental(
            cfg,
            _DatasetView(dataset, bs),  # a light wrapper providing iter_samples("val") if needed
            infer_batch=infer_batch,
            sample_id_key="path",       # key for cache/DB identity
            resolve_sample_from_id=None,
            cancel=cancel_token,
            run_id=resume_run_id,       # None => Start; int => Resume
        )

        preds_path = result.get("predictions_json")
        run_dir = Path(str(result.get("run_dir"))) if result.get("run_dir") else out_dir

        # Compute metrics from the produced predictions.json
        metrics: Dict[str, float] = {}
        if preds_path and Path(str(preds_path)).exists():
            preds = json.loads(Path(str(preds_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]
            probs_list = [p.get("probs") for p in preds]
            probs = probs_list if probs_list and all(isinstance(pr, list) and pr for pr in probs_list) else None

            avg = str(getattr(getattr(cfg, "eval", None), "params", {}).get("average", "macro"))
            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])
            strict = bool(getattr(getattr(cfg, "eval", None), "params", {}).get("metrics_strict", True))

            metrics = compute_metrics_from_config(y_true, y_pred, probs=probs, requested=requested, average=avg, strict=strict)

        # Save + upload metrics artifacts
        (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        save_summary(
            run_dir,
            metrics,
            {"task": "classification", "domain": getattr(cfg, "domain", "unknown"), "benchmark": getattr(cfg, "benchmark_name", "")},
        )
        try:
            rid = str(result.get("run_id") or run_dir.name)
            upload_file(metrics_bucket, f"metrics/{rid}/metrics.json", run_dir / "metrics.json")
            upload_file(metrics_bucket, f"metrics/{rid}/report.csv", run_dir / "report.csv")
        except Exception as e:
            print(f"[WARN] metrics/report upload failed: {e}")

        # Optional: upload full run directory (artifacts bundle)
        self._maybe_upload_artifacts(cfg, run_dir)

        return ensure_runner_result(
            {
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(preds_path) if preds_path else "",
                    "runtime_sec": f"{time.time() - t0:.3f}",
                    "run_dir": str(run_dir),
                    "run_id": str(result.get("run_id") or run_dir.name),
                    "processed": str(result.get("processed", "")),
                    "total": str(result.get("total", "")),
                },
            }
        )

    def _maybe_upload_artifacts(self, cfg: AppConfig, out_dir: Path) -> None:
        """
        Post-run convenience: upload the entire run directory to object storage
        (layout decided by upload_run_artifacts implementation). Best-effort only.
        """
        try:
            ctx = {
                "task": _task_name(cfg),
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
                "timestamp": out_dir.name,
            }
            upload_run_artifacts(out_dir, ctx)
        except Exception as e:
            print(f"[WARN] artifacts upload skipped: {e}")

    # ---------------------------- internal ---------------------------------
    @staticmethod
    def _flush_batch(model: Any,
                     batch: List[Dict[str, Any]],
                     y_true: List[int],
                     y_pred: List[int],
                     writer: "PredictionsWriter",
                     run_id: str | None = None,
                     artifacts_bucket: str | None = None,
                     s3_prefix: str | None = None) -> None:
        """
        Run a batch through the model and append results to predictions.json atomically.

        Model contract:
          - Preferred: predict_batch(paths) -> (preds, probs?)  # probs is optional
          - Fallback:  predict(path) -> int

        Resume handling:
          - After successfully processing a sample, mark completion both locally
            and in S3 (zero-byte marker) so cross-machine resume works out-of-the-box.
        """
        paths = [str(s["path"]) for s in batch]
        labels = [int(s["label"]) for s in batch]

        preds: List[int]
        probs: Optional[List[List[float]]] = None

        if hasattr(model, "predict_batch"):
            out = model.predict_batch(paths)
            if isinstance(out, tuple) and len(out) == 2:
                preds, probs = out  # type: ignore[assignment]
            else:
                preds = list(out)  # type: ignore[assignment]
        else:
            preds = [int(model.predict(p)) for p in paths]  # type: ignore[attr-defined]

        y_true.extend(labels)
        y_pred.extend([int(p) for p in preds])

        if probs is None:
            probs = [None] * len(batch)  # type: ignore[assignment]

        # Build records and append atomically
        records: List[Dict[str, Any]] = []
        for s, pred, prob in zip(batch, preds, probs):
            sid = int(s.get("id", 0))
            records.append({
                "id": sid,
                "path": str(s["path"]),
                "label": int(s["label"]),
                "pred": int(pred),
                "probs": (prob if prob is not None and len(prob) > 0 else None),
            })
        writer.append_many(records)

        # Mark completion per sample: local + S3 marker
        for s in batch:
            sid = str(int(s.get("id", 0)))
            try:
                mark_done_local(Path(writer.dst).parent, sid)
                if artifacts_bucket and s3_prefix:
                    mark_done_s3(artifacts_bucket, s3_prefix, sid)
            except Exception as e:
                print(f"[WARN] failed to mark sample {sid} as done: {e}")



# ---------------------------- dataset shim -------------------------------------


class _DatasetView:
    """
    Lightweight wrapper that normalizes dataset iteration for the incremental engine.

    If the dataset has iter_samples(split), it is used (with 'val' by default).
    Otherwise, falls back to iter(dataset).
    Note: batching is handled inside incremental_core (by the manifest of samples).
    """

    def __init__(self, dataset: Any, _bs: int):
        self._ds = dataset
        # _bs is not used here; run_incremental builds its own batches.

    def iter_samples(self, split: str = "val") -> Iterable[Dict[str, Any]]:
        if hasattr(self._ds, "iter_samples"):
            try:
                return self._ds.iter_samples(split)
            except TypeError:
                # Some adapters expose iter_samples() without a split argument
                return self._ds.iter_samples()  # type: ignore[misc]
        return iter(self._ds)