# agvision/core/runners/segmenter_runner.py
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.models.registry import load_segmenter
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.metrics.segmentation import compute_metrics_from_config

from agvision.core.eval.runs import make_run_dir
from agvision.core.eval.reporter import save_summary

# Incremental engine (single, unified)
from agvision.core.eval.incremental_core import run_incremental

# ONNX-first (graceful fallback)
try:
    from agvision.core.convert.manager import ModelConverter  # type: ignore
except Exception:
    ModelConverter = None  # type: ignore

# MinIO/S3 integration
from agvision.core.io.storage_service import upload_file, download_file
from agvision.core.io.minio_integration import ensure_model_registered_once, upload_run_artifacts


# ----------------------------- small utils ------------------------------------

def _safe_str(x: object) -> str:
    """Render enums/objects to safe path segments (no os.sep/colon)."""
    try:
        v = getattr(x, "value", x)
    except Exception:
        v = x
    return str(v).replace(os.sep, "_").replace(":", "_").strip()


def _resolve_domain(cfg: AppConfig) -> str:
    """Resolve domain from cfg (fallback to benchmark.domain or 'default')."""
    if getattr(cfg, "domain", None) is not None:
        return _safe_str(cfg.domain)
    b = getattr(cfg, "benchmark", None)
    if b and getattr(b, "domain", None) is not None:
        return _safe_str(b.domain)
    return "default"


def _resolve_benchmark(cfg: AppConfig) -> str:
    """Resolve benchmark id/name from cfg (fallback to 'benchmark')."""
    for k in ("benchmark_id", "benchmark_name"):
        v = getattr(cfg, k, None)
        if v:
            return _safe_str(v)
    b = getattr(cfg, "benchmark", None)
    if b:
        for k in ("id", "name"):
            v = getattr(b, k, None)
            if v:
                return _safe_str(v)
    return "benchmark"


def _out_dir(cfg: AppConfig) -> Path:
    """Create the per-run output directory using make_run_dir(cfg)."""
    p = Path(str(make_run_dir(cfg)))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _resolve_run_id(out_dir: Path) -> str:
    """Use RUN_ID env var if set, otherwise the leaf of out_dir (timestamp)."""
    return os.getenv("RUN_ID") or out_dir.name


def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(ds: Any) -> Iterable[Any]:
    """Robust dataset iteration across common adapter shapes."""
    if hasattr(ds, "iter_samples"):
        return ds.iter_samples()
    if hasattr(ds, "iter_images"):
        return ds.iter_images()
    return iter(ds)


def _extract_path_and_gt(sample: Any) -> Tuple[Optional[str], Optional[str], int]:
    """
    Extract (img_path, gt_mask_path, id) from typical shapes:
    - dict: {'path'|'image_path'|..., 'id', and one of ['mask_path','gt_mask_path','mask','gt','seg_mask_path']}
    - tuple/list: (image, meta{...}) or (..., meta, ...)
    """
    meta = sample
    if isinstance(sample, (list, tuple)):
        meta = sample[1] if len(sample) >= 2 and isinstance(sample[1], dict) else sample[0] if sample and isinstance(sample[0], dict) else None
    if not isinstance(meta, dict):
        return None, None, -1

    # Handle both int and string IDs
    raw_id = meta.get("id", -1)
    if isinstance(raw_id, int):
        sid = raw_id
    elif isinstance(raw_id, str):
        # Keep string IDs as-is, or convert to hash if needed for storage
        sid = raw_id
    else:
        sid = -1
    
    img = meta.get("path") or meta.get("image_path") or meta.get("img_path")
    gt = meta.get("mask_path") or meta.get("gt_mask_path") or meta.get("mask") or meta.get("gt") or meta.get("seg_mask_path")
    return (str(img) if img else None, str(gt) if gt else None, sid)


def _to_uint8_mask(arr: np.ndarray) -> np.ndarray:
    """Convert boolean or 0/1 mask to 0..255 uint8; clip numeric masks safely."""
    if arr.dtype == np.bool_:
        return (arr.astype(np.uint8) * 255)
    uniq = np.unique(arr)
    if uniq.size <= 2 and set(uniq.tolist()).issubset({0, 1}):
        return (arr.astype(np.uint8) * 255)
    return np.clip(arr.astype(np.int32), 0, 255).astype(np.uint8)


def _save_mask(mask: Union[str, Path, np.ndarray, Image.Image], dst_dir: Path, stem: str) -> Path:
    """
    Normalize a predicted mask into a file on disk and return its path.
    Accepts str/Path (already on disk), 2D np.ndarray / np.ndarray(H,W,1), or PIL.Image.
    """
    if isinstance(mask, (str, Path)):
        return Path(mask)
    dst_dir.mkdir(parents=True, exist_ok=True)
    out = dst_dir / f"{stem}.png"
    if isinstance(mask, np.ndarray):
        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = np.squeeze(mask, axis=-1)
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask array, got shape={mask.shape}")
        Image.fromarray(_to_uint8_mask(mask)).save(out)
        return out
    if isinstance(mask, Image.Image):
        mask.save(out)
        return out
    raise TypeError(f"Unsupported mask type: {type(mask)!r}")


# ----------------------------- model loading ----------------------------------

def _build_segmenter_from_script(cfg: AppConfig) -> Any:
    """Build a segmenter from a user script (models/<name>.py), entrypoint 'build' by default."""
    import importlib.util
    extra = dict(getattr(cfg.model, "extra", {}) or {})
    entry_name = str(extra.get("entrypoint", "build"))
    script_path = Path(str(extra.get("script_path"))) if extra.get("script_path") else (Path("models") / f"{cfg.model.name}.py")
    sp = script_path.resolve()
    if not sp.exists():
        raise FileNotFoundError(f"Script plugin not found: {sp}")
    spec = importlib.util.spec_from_file_location(sp.stem, sp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for: {sp}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore
    if not hasattr(module, entry_name):
        raise AttributeError(f"Entrypoint '{entry_name}' not found in {script_path}.")
    return getattr(module, entry_name)(cfg)


def _load_segmenter_with_onnx(cfg: AppConfig) -> Any:
    """ONNX-first loader; falls back to original weights via registry."""
    if cfg.model.format == ModelFormat.script:
        return _build_segmenter_from_script(cfg)
    
    # Check if format is "grabcut" (special case, doesn't need weights file)
    fmt_str = str(cfg.model.format.value if hasattr(cfg.model.format, "value") else cfg.model.format).lower()
    if fmt_str == "grabcut":
        # Load GrabCut segmenter (classical algorithm as a model)
        params = dict(getattr(cfg.eval, "params", {}) or {})
        model_params = dict(getattr(cfg.model, "extra", {}) or {})
        
        # Get parameters from model.extra or eval.params
        grabcut_iters = int(model_params.get("grabcut_iters", params.get("grabcut_iters", 5)))
        rect_multiplier = float(model_params.get("rect_multiplier", params.get("rect_multiplier", 0.6)))
        device = (getattr(cfg.eval, "device", None) or "cpu").lower()
        
        return load_segmenter({
            "kind": "grabcut",  # Tell registry to use grabcut loader
            "model_path": "grabcut",  # Dummy path for compatibility
            "device": device,
            "grabcut_iters": grabcut_iters,
            "rect_multiplier": rect_multiplier,
        })

    weights_obj = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    if not weights_obj:
        raise ValueError("Model weights/path not specified.")
    weights = Path(str(weights_obj)).expanduser().resolve()

    device_raw = getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu"
    try:
        import torch  # type: ignore
        device = "cuda:0" if (str(device_raw).lower() == "auto" and torch.cuda.is_available()) else str(device_raw)
    except Exception:
        device = str(device_raw)

    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 640)) or 640)
    params = getattr(cfg.eval, "params", {}) or {}
    extra = getattr(cfg.model, "extra", {}) or {}

    conf_thr = float(getattr(cfg.model, "conf_threshold", params.get("conf_threshold", 0.25)) or 0.25)
    iou_thr = float(getattr(cfg.model, "iou_threshold", params.get("iou_threshold", 0.50)) or 0.50)
    mask_thr = float(getattr(cfg.model, "mask_threshold", params.get("mask_threshold", 0.50)) or 0.50)

    if ModelConverter is not None:
        try:
            from inspect import signature
            conv = ModelConverter()
            kwargs = {
                "imgsz": imgsz,
                "opset": extra.get("opset", params.get("opset")),
                "simplify": bool(extra.get("simplify", params.get("simplify", True))),
                "dynamic": bool(extra.get("dynamic", params.get("dynamic", False))),
                "trusted": bool(extra.get("trusted", params.get("trusted", False))),
            }
            allowed = {k: v for k, v in kwargs.items() if k in signature(conv.ensure_onnx).parameters}
            report = conv.ensure_onnx(weights, **allowed)
            if getattr(report, "success", False) and getattr(report, "onnx", None) and Path(report.onnx).exists():
                return load_segmenter({
                    "model_path": Path(report.onnx).as_posix(),
                    "device": device,
                    "imgsz": imgsz,
                    "conf_threshold": conf_thr,
                    "iou_threshold": iou_thr,
                    "mask_threshold": mask_thr,
                })
        except Exception:
            pass  # graceful fallback

    return load_segmenter({
        "model_path": weights.as_posix(),
        "device": device,
        "imgsz": imgsz,
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
        "mask_threshold": mask_thr,
    })


# -------------------------------- runner --------------------------------------

class SegmenterRunner(BaseRunner):
    """
    Segmentation runner aligned to incremental_core:
      - ONNX-first model loading with graceful fallback
      - Single incremental engine (run_incremental)
      - Smooth progress (emit after each real batch, capped at 99%)
      - Eval-only flow (predictions.json) or full inference path
      - Post-run uploads (metrics/report + artifacts)
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0 = time.time()
        out_dir = _out_dir(cfg)
        run_id = _resolve_run_id(out_dir)

        artifacts_bucket = os.getenv("ARTIFACTS_BUCKET", "artifacts")
        metrics_bucket = os.getenv("METRICS_BUCKET", "metrics")

        # --- progress wiring (matches detector/classifier) ---
        _eval_params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
        _signals = _eval_params.get("signals", None)
        _total_samples = int(_eval_params.get("total_samples", 0) or 0)
        _batch_size_cfg = int(getattr(getattr(cfg, "eval", None), "batch_size", 1) or 1)
        if _total_samples <= 0:
            _total_samples = 1
        if _batch_size_cfg <= 0:
            _batch_size_cfg = 1
        _processed_samples = {"n": 0}
        # ----------------------------------------------------

        # Pre-run: optional model pull + one-time registration
        try:
            model_name = getattr(cfg.model, "name", None)
            model_ver  = getattr(cfg.model, "version", None)
            local_w    = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
            if model_name and model_ver and local_w:
                key = f"models/{model_name}/{model_ver}/model.onnx"
                download_file(os.getenv("MODEL_BUCKET", "models"), key, Path(str(local_w)), skip_if_exists=True)
            if local_w:
                lw = Path(str(local_w)).expanduser().resolve()
                ensure_model_registered_once(lw, name_hint=(getattr(cfg, "benchmark_name", None) or _resolve_benchmark(cfg)))
        except Exception as e:
            print(f"[WARN] pre-run model ops skipped: {e}")

        # (A) Eval-only path: compute metrics from provided predictions.json
        eval_params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
        resume_run_id: Optional[int] = None
        _rr = eval_params.get("resume_run_id")
        if _rr not in (None, "", 0, "0"):
            try:
                resume_run_id = int(_rr)
            except Exception:
                resume_run_id = None

        pred_json_path = eval_params.get("predictions_json")

        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))

            # Build id -> GT path map from dataset (support both int and str IDs)
            id_to_gt: Dict[Any, Optional[Path]] = {}
            for s in _iter_samples(dataset):
                img_path, gt_path, sid = _extract_path_and_gt(s)
                if sid != -1 and sid is not None:
                    id_to_gt[sid] = Path(gt_path) if gt_path else None

            y_true_paths: List[Path] = []
            y_pred_paths: List[Path] = []
            for p in preds:
                sid = p.get("id", -1)  # Keep original type (int or str)
                gt = id_to_gt.get(sid)
                pr = Path(str(p.get("mask"))) if p.get("mask") else None
                if gt and pr and gt.exists() and pr.exists():
                    y_true_paths.append(gt)
                    y_pred_paths.append(pr)

            requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or [])
            if not requested:
                raise ValueError("cfg.eval.metrics must be a non-empty list (e.g., ['miou','pixel_accuracy']).")

            metrics = compute_metrics_from_config(y_true_paths, y_pred_paths, requested=requested, params=eval_params)

            (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
            save_summary(out_dir, metrics, {
                "task": "Segmentation",
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
            })
            try:
                upload_file(metrics_bucket, f"metrics/{run_id}/metrics.json", out_dir / "metrics.json")
                upload_file(metrics_bucket, f"metrics/{run_id}/report.csv", out_dir / "report.csv")
            except Exception as e:
                print(f"[WARN] metrics/report upload failed: {e}")

            self._maybe_upload_artifacts(cfg, out_dir)

            runtime_sec = time.time() - t0
            return ensure_runner_result({
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(preds_path),
                    "runtime_sec": f"{runtime_sec:.3f}",
                    "run_dir": str(out_dir),
                    "run_id": run_id_for_ui,
                    "processed": processed_for_ui,
                    "total": total_for_ui,
                },
            })



        # (B) Inference path via incremental_core
        model = _load_segmenter_with_onnx(cfg)
        batch_size = _batch_size_cfg
        masks_dir = out_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)

        def infer_batch(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            """
            Return one record per input sample:
            {"id": int, "path": str, "mask": str(Path-to-predicted-mask)}
            """
            # Resolve paths and ids (support both int and str IDs)
            inputs: List[Tuple[str, Optional[str], Any]] = []
            for s in samples:
                img_path, gt_path, sid = _extract_path_and_gt(s)
                if img_path is None or sid == -1 or sid is None:
                    continue
                inputs.append((img_path, gt_path, sid))
            if not inputs:
                return []

            # Predict
            img_paths = [p for (p, _, _) in inputs]
            if hasattr(model, "predict_batch"):
                masks = list(model.predict_batch(img_paths))  # type: ignore[attr-defined]
            else:
                masks = [model.predict(p) for p in img_paths]  # type: ignore[attr-defined]

            if len(masks) != len(inputs):
                raise RuntimeError("predict(_batch) must return one mask per input.")

            # Persist masks and build per-sample records
            out: List[Dict[str, Any]] = []
            for (img_path, _gt, sid), m in zip(inputs, masks):
                # Use string ID if available, otherwise format as int
                mask_filename = str(sid) if isinstance(sid, str) else f"{sid:08d}"
                pred_path = _save_mask(m, masks_dir, mask_filename)
                out.append({"id": sid, "path": str(img_path), "mask": str(pred_path)})

            # Emit smooth progress AFTER finishing the heavy batch
            try:
                _processed_samples["n"] += len(inputs)
                if _signals is not None and hasattr(_signals, "progress"):
                    pct = int((_processed_samples["n"] * 100) / max(1, _total_samples))
                    _signals.progress.emit(min(pct, 99))  # keep final 100% for EvalWorker finalize
            except Exception:
                pass

            return out

        result = run_incremental(
            cfg,
            _DatasetView(dataset, batch_size),
            infer_batch=infer_batch,
            sample_id_key="path",       # stable id key for resume/hashing
            resolve_sample_from_id=None,
            cancel=cancel_token,
            run_id=resume_run_id,                # None => start fresh
        )

        preds_path = str(result.get("predictions_json") or (out_dir / "predictions.json"))

        run_id_for_ui = result.get("run_id")
        try:
            processed_for_ui = int(result.get("processed", 0))
            total_for_ui = int(result.get("total", 0))
        except Exception:
            processed_for_ui = 0
            total_for_ui = 0


        # ------------------------- metrics computation -------------------------
        # Build id -> GT path map from dataset (support both int and str IDs)
        id_to_gt: Dict[Any, Optional[Path]] = {}
        for s in _iter_samples(dataset):
            img_path, gt_path, sid = _extract_path_and_gt(s)
            if sid != -1 and sid is not None:
                id_to_gt[sid] = Path(gt_path) if gt_path else None

        # Read predictions.json returned by incremental_core (our per-sample schema)
        y_true_paths: List[Path] = []
        y_pred_paths: List[Path] = []
        try:
            preds = json.loads(Path(preds_path).read_text(encoding="utf-8"))
            for p in preds:
                sid = p.get("id", -1)  # Keep original type (int or str)
                gt = id_to_gt.get(sid)
                pr = Path(str(p.get("mask"))) if p.get("mask") else None
                if gt and pr and gt.exists() and pr.exists():
                    y_true_paths.append(gt)
                    y_pred_paths.append(pr)
        except Exception:
            # If predictions file missing/corrupt, continue with empty lists (metrics may be empty)
            pass

        requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or [])
        if not requested:
            raise ValueError("cfg.eval.metrics must be a non-empty list (e.g., ['miou','pixel_accuracy']).")
        extra = dict(getattr(getattr(cfg, "eval", None), "params", {}) or {})

        metrics = compute_metrics_from_config(y_true_paths, y_pred_paths, requested=requested, params=extra)

        (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        save_summary(out_dir, metrics, {"task": "Segmentation", "domain": _resolve_domain(cfg), "benchmark": _resolve_benchmark(cfg)})

        try:
            upload_file(metrics_bucket, f"metrics/{run_id}/metrics.json", out_dir / "metrics.json")
            upload_file(metrics_bucket, f"metrics/{run_id}/report.csv", out_dir / "report.csv")
        except Exception as e:
            print(f"[WARN] metrics/report upload failed: {e}")

        # Core artifacts (handy for UI download links / debugging)
        try:
            prefix = f"artifacts/{run_id}/"
            for fname in ("predictions.json", "progress.json", "run_config.json", "config.used.json"):
                fp = out_dir / fname
                if fp.exists():
                    upload_file(artifacts_bucket, prefix + fname, fp)
        except Exception as e:
            print(f"[WARN] core artifacts upload failed: {e}")

        self._maybe_upload_artifacts(cfg, out_dir)

        runtime_sec = time.time() - t0
        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "runtime_sec": f"{time.time() - t0:.3f}",
                "run_dir": str(out_dir),
                "run_id": run_id,
            },
        })

    @staticmethod
    def _maybe_upload_artifacts(cfg: AppConfig, out_dir: Path) -> None:
        """Upload the whole run directory to object storage (best-effort)."""
        try:
            ctx = {
                "task": "Segmentation",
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
