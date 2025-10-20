# core/runners/classifier_runner.py
from __future__ import annotations

import json
import os
import time
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Optional: remove if unused
from core.models.onnx_classifier import OnnxClassifier

# MinIO high-level helpers (model one-time registration + artifacts upload)
from core.io.minio_integration import (
    ensure_model_registered_once,
    upload_run_artifacts,
)

# S3-compat storage service (task-specified API)
from core.io.storage_service import upload_file, download_file, list_objects

from core.runners.base import BaseRunner
from core.config.schema import AppConfig, ModelFormat
from core.models.registry import load_classifier
from core.types.runner_result import RunnerResult, ensure_runner_result
from core.metrics.classification import compute_metrics_from_config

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


def _task_name(_: AppConfig) -> str:
    return "Classification"


def _resolve_domain(cfg: AppConfig) -> str:
    if hasattr(cfg, "domain") and cfg.domain is not None:
        return _safe_str(cfg.domain)
    if hasattr(cfg, "benchmark") and getattr(cfg.benchmark, "domain", None) is not None:
        return _safe_str(cfg.benchmark.domain)
    return "default"


def _resolve_benchmark(cfg: AppConfig) -> str:
    for key in ("benchmark_id", "benchmark_name"):
        if hasattr(cfg, key) and getattr(cfg, key):
            return _safe_str(getattr(cfg, key))
    if hasattr(cfg, "benchmark"):
        for key in ("id", "name"):
            if hasattr(cfg.benchmark, key) and getattr(cfg.benchmark, key):
                return _safe_str(getattr(cfg.benchmark, key))
    return "benchmark"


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
    print(f"[DEBUG] Model weights path: {weights}")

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
            # --- call ModelConverter.ensure_onnx robustly using introspection ---
            from inspect import signature

            conv = ModelConverter()
            extra = getattr(cfg.model, "extra", {}) or {}
            params_cfg = getattr(cfg.eval, "params", {}) or {}

            # candidate args we may want to pass (common across versions)
            candidate_kwargs = {
                "imgsz": imgsz,
                "opset": extra.get("opset", params_cfg.get("opset", None)),
                "simplify": bool(extra.get("simplify", params_cfg.get("simplify", True))),
                "dynamic": bool(extra.get("dynamic", params_cfg.get("dynamic", False))),
                "trusted": bool(extra.get("trusted", params_cfg.get("trusted", False))),
                # prefer 'task' if supported; many converters may not have it
                "task": str(extra.get("task", params_cfg.get("task", "classify"))),
                "arch": str(extra.get("arch", params_cfg.get("arch", "resnet18"))),  # Add this if using arch in handler
            }

            # keep only kwargs that the current ensure_onnx accepts
            sig = signature(conv.ensure_onnx)
            allowed = {}
            for k, v in candidate_kwargs.items():
                if k in sig.parameters:
                    allowed[k] = v
            # call with only allowed kwargs
            print(f"[DEBUG] Calling ModelConverter.ensure_onnx with args: {list(allowed.keys())}")
            report = conv.ensure_onnx(weights, **allowed)

            if report.success and report.onnx:
                print(f"[DEBUG] ONNX conversion successful: Using {report.onnx}")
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

        except Exception as e:
            # non-fatal, fall back to original weights
            print(f"[WARN] ONNX conversion failed or error in ModelConverter: {e}")

    print("[DEBUG] Falling back to original weights (registry loader).")
    # Final fallback: ask registry to load original weights path
    try:
        return load_classifier({
            "model_path": str(weights.as_posix()),
            "device": device,
            "imgsz": imgsz,
            "mean": mean,
            "std": std,
            "return_probs": return_probs,
        })
    except Exception as e:
        raise RuntimeError(f"[CRITICAL] Failed to build/load classifier for model={weights!s}: {e}")
    

def _resolve_run_id(out_dir: Path) -> str:
    """
    Derive a stable run_id from ENV or use the output directory leaf (timestamp).
    """
    return os.getenv("RUN_ID") or out_dir.name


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
    AppConfig-native classification runner.runner.

    Modes:
        (A) Eval-only:
          If cfg.eval.params['predictions_json'] is provided, load predictions and          If cfg.eval.params['predictions_json'] is provided, load predictions and
          compute metrics without running inference.
        (B) Inference:
          Otherwise, build a model by cfg.model.format and run batched inference. by cfg.model.format and run batched inference.

    Outputs:
      - metrics: accuracy / precision / recall / f1 (see compute_metrics_from_config)config)
      - artifacts:
          * predictions_json        (per-sample predictions [+ optional probs])
          * runtime_sec             (wall-clock runtime as a string)
          * run_dir                 (output directory created for this run)

    Storage integration:
      - Optional one-time model registration to S3 (idempotent).
      - Optional in-run partial uploads (overlays) [hook ready].
      - Post-run upload of metrics.json to metrics/{run_id}/metrics.json.
      - Optional upload of the entire run directory to artifacts/... (for convenience).
      - Resume support by skipping samples that already have uploaded overlays.
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0 = time.time()
        out_dir = _out_dir(cfg)
        preds_path = out_dir / "predictions.json"

        # Resolve run_id and resume settings
        run_id = _resolve_run_id(out_dir)
        resume_enabled = os.getenv("RESUME_ENABLED", "true").lower() == "true"
        already_done = _list_completed_image_ids(run_id) if resume_enabled else set()

        # ---------------- MinIO: one-time model registration ----------------
        try:
            local_weights = (getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None))
            if not local_weights:
                raise ValueError("cfg.model.weights/path is not set.")
            local_weights_path = Path(str(local_weights)).expanduser().resolve()
            if not local_weights_path.exists():
                raise FileNotFoundError(f"Local model weights not found: {local_weights_path}")

            name_hint = getattr(cfg, "benchmark_name", None) or _resolve_benchmark(cfg)
            ensure_model_registered_once(local_weights_path, name_hint=name_hint)
        except Exception as e:
            # Non-fatal: registration is an optional side-effect.
            print(f"[WARN] MinIO model registration skipped: {e}")
        # --------------------------------------------------------------------

        # --------- (A) Eval-only: use precomputed predictions ----------
        pred_json_path = getattr(cfg.eval, "params", {}).get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]

            probs_list = [p.get("probs") for p in preds]
            probs = None
            if probs_list and all(isinstance(pr, list) and len(pr) > 0 for pr in probs_list):
                probs = probs_list  # type: ignore[assignment]

            avg = str(getattr(getattr(cfg, "eval", None), "params", {}).get("average", "macro"))
            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])
            strict = bool(getattr(getattr(cfg, "eval", None), "params", {}).get("metrics_strict", True))

            metrics = compute_metrics_from_config(
                y_true, y_pred, probs=probs, requested=requested, average=avg, strict=strict
            )

            self._maybe_upload_artifacts(cfg, out_dir)

            return ensure_runner_result({
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(pred_json_path),
                    "runtime_sec": f"{time.time() - t0:.3f}",
                    "run_dir": str(out_dir),
                },
            })

        # --------- (B) Inference ----------
        # NOTE: use ONNX-aware loader that tries conversion first
        model = _load_classifier_with_onnx(cfg)

        # UI batch_size groups file I/O; the backend may internally chunk to static batch if needed.
        bs = int(getattr(getattr(cfg, "eval", None), "batch_size", 16) or 16)

        y_true: List[int] = []
        y_pred: List[int] = []
        all_preds: List[Dict[str, Any]] = []

        batch: List[Dict[str, Any]] = []
        batch_id = 0
        for sample in _iter_samples(dataset):
            if _is_cancelled(cancel_token):
                break
            if resume_enabled and int(sample.get("id", -1)) in already_done:
                continue
            batch.append(sample)
            if len(batch) >= bs:
                self._flush_batch(model, batch, y_true, y_pred, all_preds, run_id=run_id, batch_id=batch_id)
                batch.clear()
                batch_id += 1

        if batch and not _is_cancelled(cancel_token):
            self._flush_batch(model, batch, y_true, y_pred, all_preds, run_id=run_id, batch_id=batch_id)

        preds_path.write_text(json.dumps(all_preds, ensure_ascii=False), encoding="utf-8")

        # Compute metrics
        avg = str(getattr(getattr(cfg, "eval", None), "params", {}).get("average", "macro"))
        requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or [])
        probs_list = [p.get("probs") for p in all_preds]
        probs = None
        if probs_list and all(isinstance(pr, list) and len(pr) > 0 for pr in probs_list):
            probs = probs_list  # type: ignore[assignment]
        strict = bool(getattr(getattr(cfg, "eval", None), "params", {}).get("metrics_strict", True))

        metrics = compute_metrics_from_config(
            y_true, y_pred, probs=probs, requested=requested, average=avg, strict=strict
        )

        # Save and upload metrics.json to metrics/{run_id}/metrics.json
        metrics_path = out_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        try:
            metrics_key = f"metrics/{run_id}/metrics.json"
            upload_file(os.getenv("METRICS_BUCKET", "metrics"), metrics_key, metrics_path)
        except Exception as e:
            print(f"[WARN] metrics upload failed: {e}")

        # Optional: upload the whole run directory for convenience
        self._maybe_upload_artifacts(cfg, out_dir)

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "runtime_sec": f"{time.time() - t0:.3f}",
                "run_dir": str(out_dir),
            },
        })

    # ---------------------------- internal ---------------------------------

    @staticmethod
    def _flush_batch(model: Any, batch: List[Dict[str, Any]],
                     y_true: List[int], y_pred: List[int],
                     out_json: List[Dict[str, Any]],
                     run_id: str | None = None, batch_id: int | None = None) -> None:
        """
        Run a batch through the model and append results to collectors.

        Model contract:
          - Preferred: predict_batch(paths) -> (preds, probs?)  # probs is optional
          - Fallback:  predict(path) -> int                     # single-file API

        Optional (ready-to-use hook):
          - Generate per-sample overlay files and upload to:
            artifacts/{run_id}/{batch_id}/overlay_{image_id}.png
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
        for s, pred, prob in zip(batch, preds, probs):
            out_json.append({
                "id": int(s.get("id", 0)),
                "path": str(s["path"]),
                "label": int(s["label"]),
                "pred": int(pred),
                "probs": (prob if prob is not None and len(prob) > 0 else None),
            })

            # Example (commented): upload overlay if you generate one.
            # overlay_path = Path(temp_dir) / f"overlay_{int(s['id'])}.png"
            # generate_overlay(input_path=str(s["path"]), pred=int(pred), save_to=str(overlay_path))
            # if run_id is not None and batch_id is not None and overlay_path.exists():
            #     key = f"artifacts/{run_id}/{batch_id}/overlay_{int(s['id'])}.png"
            #     upload_file(os.getenv("ARTIFACTS_BUCKET", "artifacts"), key, overlay_path)

    def _maybe_upload_artifacts(self, cfg: AppConfig, out_dir: Path) -> None:
        """
        Upload the run directory to S3 if ARTIFACTS_* env is configured.
        """
        try:
            ts = out_dir.name  # timestamp leaf
            ctx = {
                "task": _task_name(cfg),
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
                "timestamp": ts,
            }
            upload_run_artifacts(out_dir, ctx)
        except Exception as e:
            print(f"[WARN] artifacts upload skipped: {e}")
