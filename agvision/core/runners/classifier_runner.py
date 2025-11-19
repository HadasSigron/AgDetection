# core/runners/classifier_runner.py
from __future__ import annotations

import json
import os
import time
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.models.registry import load_classifier
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.metrics.classification import compute_metrics_from_config
from agvision.core.eval.reporter import save_summary
from agvision.core.utils.dynamic_batch import auto_tune_batch_size


# Object Storage (MinIO/S3) integration
from agvision.core.io.minio_integration import ensure_model_registered_once, upload_run_artifacts
from agvision.core.io.storage_service import upload_file, download_file

# Incremental engine
from agvision.core.eval.incremental_core import run_incremental

# Optional ONNX conversion manager (graceful fallback if absent)
try:
    from agvision.core.convert.manager import ModelConverter  # type: ignore
except Exception:
    ModelConverter = None  # type: ignore


# ------------------------------- small utils ----------------------------------

def _safe_str(x: object) -> str:
    """Return a filesystem-safe string for path segments and identifiers."""
    try:
        val = getattr(x, "value", x)
    except Exception:
        val = x
    return str(val).replace(os.sep, "_").replace(":", "_").strip()


def _task_name(_: AppConfig) -> str:
    """Canonical task name for artifacts layout."""
    return "Classification"


def _resolve_domain(cfg: AppConfig) -> str:
    """Resolve domain from cfg with safe fallback."""
    if getattr(cfg, "domain", None) is not None:
        return _safe_str(cfg.domain)
    b = getattr(cfg, "benchmark", None)
    if b and getattr(b, "domain", None) is not None:
        return _safe_str(b.domain)
    return "default"


def _resolve_benchmark(cfg: AppConfig) -> str:
    """Resolve benchmark id/name from cfg with safe fallback."""
    for key in ("benchmark_id", "benchmark_name"):
        v = getattr(cfg, key, None)
        if v:
            return _safe_str(v)
    b = getattr(cfg, "benchmark", None)
    if b:
        for key in ("id", "name"):
            v = getattr(b, key, None)
            if v:
                return _safe_str(v)
    return "benchmark"


def _runs_root(cfg: AppConfig) -> Path:
    """Resolve runs root directory from cfg (outputs/paths) with default fallback."""
    root = getattr(getattr(cfg, "outputs", None), "root_dir", None)
    if root:
        return Path(str(root))
    root = getattr(getattr(cfg, "paths", None), "runs_root", None)
    if root:
        return Path(str(root))
    return Path("runs")


def _out_dir(cfg: AppConfig) -> Path:
    """
    Create the per-run output directory.

    Layout:
        runs/<Task>/<Domain>/<Benchmark>/<YYYYmmdd_%H%M%S>/

    If cfg.eval.params['out_dir'] is provided, it is used verbatim.
    """
    params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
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
    Import a Python module from an absolute path without packaging.
    The module is expected to expose a callable entrypoint (default: 'build').
    """
    sp = script_path.expanduser().resolve()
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
    Build a classifier instance via a user script.

    Lookup order:
      - cfg.model.extra['script_path']
      - models/<cfg.model.name>.py

    Entrypoint name:
      - cfg.model.extra['entrypoint'] or 'build'
    """
    extra = dict(getattr(cfg.model, "extra", {}) or {})
    entry_name = str(extra.get("entrypoint", "build"))
    script_path = Path(str(extra["script_path"])) if extra.get("script_path") else (Path("models") / f"{cfg.model.name}.py")

    module = _dynamic_import(script_path)
    if not hasattr(module, entry_name):
        raise AttributeError(
            f"Entrypoint '{entry_name}' not found in {script_path}. "
            f"Expected a callable that returns a model."
        )
    return getattr(module, entry_name)(cfg)


def _load_classifier_with_onnx(cfg: AppConfig) -> Any:
    """
    ONNX-first loader:
      1) If cfg.model.format == script → load via user script.
      2) If ModelConverter available → try ensure_onnx(...) and load the ONNX.
      3) Otherwise → load the original weights via registry.
    """
    # 1) Script plugin
    if cfg.model.format == ModelFormat.script:
        return _build_classifier_from_script(cfg)

    # 2) Resolve weights/path
    weights_obj = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    if weights_obj is None:
        raise ValueError("Model weights/path not specified in cfg.model (weights/path).")
    weights = Path(str(weights_obj)).expanduser().resolve()

    # 3) Device (support 'auto' if torch available)
    device_raw = getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu"
    try:
        import torch  # type: ignore
        device = "cuda:0" if str(device_raw).lower() == "auto" and torch.cuda.is_available() else str(device_raw)
    except Exception:
        device = str(device_raw)

    # 4) Common inference params
    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 224)) or 224)
    params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
    extra = getattr(cfg.model, "extra", {}) or {}
    mean = tuple(extra.get("mean", params.get("mean", (0.485, 0.456, 0.406))))
    std = tuple(extra.get("std", params.get("std", (0.229, 0.224, 0.225))))
    return_probs = bool(extra.get("return_probs", params.get("return_probs", True)))

    # 5) Try ONNX conversion if possible
    if ModelConverter is not None:
        try:
            from inspect import signature

            conv = ModelConverter()
            candidate_kwargs = {
                "imgsz": imgsz,
                "opset": extra.get("opset", params.get("opset")),
                "simplify": bool(extra.get("simplify", params.get("simplify", True))),
                "dynamic": bool(extra.get("dynamic", params.get("dynamic", False))),
                "trusted": bool(extra.get("trusted", params.get("trusted", False))),
                "task": str(extra.get("task", params.get("task", "classify"))),
                "arch": str(extra.get("arch", params.get("arch", "resnet18"))),
            }
            # Keep only supported kwargs
            allowed = {k: v for k, v in candidate_kwargs.items() if k in signature(conv.ensure_onnx).parameters}
            report = conv.ensure_onnx(weights, **allowed)
            if getattr(report, "success", False) and getattr(report, "onnx", None):
                return load_classifier(
                    {
                        "model_path": Path(report.onnx).as_posix(),
                        "device": device,
                        "imgsz": imgsz,
                        "mean": mean,
                        "std": std,
                        "return_probs": return_probs,
                    }
                )
        except Exception:
            # Non-fatal: fall back to original weights
            pass

    # 6) Final fallback – load original weights via registry
    return load_classifier(
        {
            "model_path": weights.as_posix(),
            "device": device,
            "imgsz": imgsz,
            "mean": mean,
            "std": std,
            "return_probs": return_probs,
        }
    )


def _resolve_run_id(out_dir: Path) -> str:
    """Use RUN_ID from env when provided; otherwise the out_dir leaf (timestamp)."""
    return os.getenv("RUN_ID") or out_dir.name


# ------------------------------- main runner ----------------------------------

class ClassifierRunner(BaseRunner):
    """
    AppConfig-native classification runner.

    Modes:
      (A) Eval-only:
          If cfg.eval.params['predictions_json'] is provided → load predictions and
          compute metrics without running inference.
      (B) Inference:
          Otherwise → build a model (ONNX preferred) and run incremental inference.

    Outputs:
      - metrics: accuracy / precision / recall / f1 (see compute_metrics_from_config)
      - artifacts:
          * predictions_json
          * runtime_sec
          * run_dir
          * run_id
          * processed / total (when incremental engine returns them)

    Storage:
      - Optional one-time model registration to S3.
      - Post-run uploads: metrics.json + report.csv.
      - Optional upload of entire run dir (upload_run_artifacts).
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0 = time.time()
        out_dir = _out_dir(cfg)
        metrics_bucket = os.getenv("METRICS_BUCKET", "metrics")



        # --- Progress wiring from EvalWorker (trustworthy batch-based progress) ---
        _eval_params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
        _signals = _eval_params.get("signals", None)
        _total_samples = int(_eval_params.get("total_samples", 0) or 0)
        _batch_size_cfg = int(getattr(getattr(cfg, "eval", None), "batch_size", 16) or 16)
        # Guard rails
        if _total_samples <= 0:
            _total_samples = 1
        if _batch_size_cfg <= 0:
            _batch_size_cfg = 1
        # Counter we will update after every real inference batch:
        _processed_samples = {"n": 0}
        # -------------------------------------------------------------------------


        # Minimal additions used for artifact uploads during/after inference
        rid = _resolve_run_id(out_dir)
        artifacts_bucket = os.getenv("ARTIFACTS_BUCKET", "artifacts")
        _batch_counter = {"i": 0}

        # ----------------------- pre-run: models pull + register ----------------
        try:
            model_name = getattr(cfg.model, "name", None)
            model_ver = getattr(cfg.model, "version", None)
            local_w = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
            if model_name and model_ver and local_w:
                # Best-effort fetch from object storage to local cache
                key = f"models/{model_name}/{model_ver}/model.onnx"
                download_file(os.getenv("MODEL_BUCKET", "models"), key, Path(str(local_w)), skip_if_exists=True)
            if local_w:
                lw = Path(str(local_w)).expanduser().resolve()
                name_hint = getattr(cfg, "benchmark_name", None) or _resolve_benchmark(cfg)
                ensure_model_registered_once(lw, name_hint=name_hint)
        except Exception as e:
            print(f"[WARN] pre-run model ops skipped: {e}")

        # ------------------------------ (A) Eval-only --------------------------
        eval_params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
        pred_json_path = eval_params.get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]
            probs_list = [p.get("probs") for p in preds]
            probs = probs_list if probs_list and all(isinstance(pr, list) and pr for pr in probs_list) else None

            average = str(eval_params.get("average", "macro"))
            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])
            strict = bool(eval_params.get("metrics_strict", True))

            metrics = compute_metrics_from_config(y_true, y_pred, probs=probs, requested=requested, average=average, strict=strict)

            # Save + upload metrics artifacts
            (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
            save_summary(
                out_dir,
                metrics,
                {"task": "classification", "domain": getattr(cfg, "domain", "unknown"), "benchmark": getattr(cfg, "benchmark_name", "")},
            )
            try:
                rid2 = _resolve_run_id(out_dir)
                upload_file(metrics_bucket, f"metrics/{rid2}/metrics.json", out_dir / "metrics.json")
                upload_file(metrics_bucket, f"metrics/{rid2}/report.csv", out_dir / "report.csv")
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

        # --------------------------- (B) Inference path ------------------------
        model = _load_classifier_with_onnx(cfg)
        batch_size = int(getattr(getattr(cfg, "eval", None), "batch_size", 16) or 16)
        tuned_batch_size = auto_tune_batch_size(model, dataset, cfg, batch_size)

        try:
            cfg.eval.batch_size = tuned_batch_size
        except Exception:
            pass

        def infer_batch(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            """
            Vectorized batch inference used by the incremental engine.

            Input:
                list of samples each with: 'path' (str), 'label' (int), optional 'id'.
            Output:
                list of dicts per sample: {"id", "path", "label", "pred", "probs?"}
            """
            paths = [str(s["path"]) for s in samples]
            # Prefer predict_batch; fallback to per-sample predict
            if hasattr(model, "predict_batch"):
                out = model.predict_batch(paths)
                if isinstance(out, tuple) and len(out) == 2:
                    preds, probs = out
                else:
                    preds, probs = list(out), None
            else:
                preds = [int(model.predict(p)) for p in paths]  # type: ignore[attr-defined]
                probs = None

            if probs is None:
                probs = [None] * len(samples)

            # Minimal addition: upload a zero-byte placeholder overlay per sample
            # so that progress exists in object storage during the run.
            _batch_counter["i"] += 1
            batch_idx = _batch_counter["i"]
            try:
                import tempfile
                tmp_path = None
                for i, s in enumerate(samples):
                    img_id_raw = s.get("id", i)
                    try:
                        img_id = int(img_id_raw) if isinstance(img_id_raw, (int, float, str)) else i
                    except Exception:
                        img_id = i
                    key = f"artifacts/{rid}/{batch_idx}/overlay_{int(img_id)}.png"
                    with tempfile.NamedTemporaryFile(delete=False) as tmp:
                        tmp_path = tmp.name
                    # create empty file as placeholder
                    open(tmp_path, "wb").close()
                    upload_file(artifacts_bucket, key, tmp_path)
                    try:
                        Path(tmp_path).unlink(missing_ok=True)
                    except Exception:
                        pass
            except Exception as e:
                print(f"[WARN] overlay upload failed for batch {batch_idx}: {e}")
            # --- Emit trustworthy progress AFTER doing the heavy batch inference ---
            try:
                _processed_samples["n"] += len(samples)
                if _signals is not None and hasattr(_signals, "progress"):
                    pct = int((_processed_samples["n"] * 100) / max(1, _total_samples))
                    # keep UI smooth; cap at 99 — EvalWorker will push 100 at the very end
                    _signals.progress.emit(min(pct, 99))
            except Exception:
                pass
            # ----------------------------------------------------------------------

            return [
                {
                    "id": int(s.get("id", 0)) if isinstance(s.get("id", 0), (int, float, str)) else 0,
                    "path": str(s["path"]),
                    "label": int(s.get("label", 0)),
                    "pred": int(pr),
                    "probs": (pb if pb is not None and (not isinstance(pb, list) or len(pb) > 0) else None),
                }
                for s, pr, pb in zip(samples, preds, probs)
            ]

        # Resume if a run_id provided
        resume_run_id: Optional[int] = None
        eval_cfg = getattr(cfg, "eval", None)

        if eval_cfg is not None:
            resume_run_id = getattr(eval_cfg, "resume_run_id", None)

            if resume_run_id is None:
                eval_params_local = getattr(eval_cfg, "params", {}) or {}
                resume_run_id = eval_params_local.get("resume_run_id")

        if resume_run_id is not None:
            try:
                resume_run_id = int(resume_run_id)
            except Exception:
                resume_run_id = None

        # Run the incremental engine
        result = run_incremental(
            cfg,
            _DatasetView(dataset, tuned_batch_size),
            infer_batch=infer_batch,
            sample_id_key="path",
            resolve_sample_from_id=lambda sid: {"path": sid},
            cancel=cancel_token,
            run_id=resume_run_id,  # None => start fresh; int => resume
        )

        preds_path = result.get("predictions_json")
        run_dir = Path(str(result.get("run_dir") or out_dir))

        # Compute metrics from produced predictions.json (if any)
        metrics: Dict[str, float] = {}
        if preds_path and Path(str(preds_path)).exists():
            preds = json.loads(Path(str(preds_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]
            probs_list = [p.get("probs") for p in preds]
            probs = probs_list if probs_list and all(isinstance(pr, list) and pr for pr in probs_list) else None

            average = str(eval_params.get("average", "macro"))
            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or ["accuracy", "precision", "recall", "f1"])
            strict = bool(eval_params.get("metrics_strict", True))

            metrics = compute_metrics_from_config(y_true, y_pred, probs=probs, requested=requested, average=average, strict=strict)

        # Save + upload metrics artifacts
        (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        save_summary(
            run_dir,
            metrics,
            {"task": "classification", "domain": getattr(cfg, "domain", "unknown"), "benchmark": getattr(cfg, "benchmark_name", "")},
        )
        try:
            rid3 = str(result.get("run_id") or run_dir.name)
            upload_file(metrics_bucket, f"metrics/{rid3}/metrics.json", run_dir / "metrics.json")
            upload_file(metrics_bucket, f"metrics/{rid3}/report.csv", run_dir / "report.csv")
        except Exception as e:
            print(f"[WARN] metrics/report upload failed: {e}")

        # ------------------ Minimal explicit artifact uploads ------------------
        # Upload core run files to ARTIFACTS_BUCKET under artifacts/{run_id}/
        try:
            prefix = f"artifacts/{rid}/"
            for fname in ("predictions.json", "progress.json", "run_config.json", "config.used.json"):
                fpath = run_dir / fname
                if fpath.exists():
                    upload_file(artifacts_bucket, prefix + fname, fpath)
        except Exception as e:
            print(f"[WARN] core artifacts upload failed: {e}")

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

    # ---------------------------- internal ---------------------------------

    def _maybe_upload_artifacts(self, cfg: AppConfig, out_dir: Path) -> None:
        """
        Best-effort upload of the entire run directory to object storage.
        The actual layout is defined by upload_run_artifacts(...).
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


# ---------------------------- dataset shim -------------------------------------

class _DatasetView:
    """
    Lightweight adapter exposing iter_samples(split='val') when available,
    otherwise falling back to simple iteration. Batching is managed inside
    the incremental engine.
    """

    def __init__(self, dataset: Any, _bs: int):
        self._ds = dataset

    def iter_samples(self, split: str = "val") -> Iterable[Dict[str, Any]]:
        if hasattr(self._ds, "iter_samples"):
            try:
                return self._ds.iter_samples(split)
            except TypeError:
                return self._ds.iter_samples()  # type: ignore[misc]
        return iter(self._ds)
