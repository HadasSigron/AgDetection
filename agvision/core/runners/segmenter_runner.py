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

# Use your project eval helpers (consistent with DetectorRunner)
from agvision.core.eval.runs import make_run_dir
from agvision.core.eval.reporter import save_predictions, save_summary

# NEW: incremental resume utilities (same ones used by classifier/detector)
from agvision.core.eval.incremental import (
    PredictionsWriter, ResumeContext, discover_done_ids,
    mark_done_local, mark_done_s3,
    compute_config_signature, should_disable_resume, write_config_signature,
)


# Optional ONNX conversion orchestrator (graceful fallback)
try:
    from agvision.core.convert.manager import ModelConverter  # type: ignore
except Exception:
    ModelConverter = None  # type: ignore

# S3/MinIO integration (same surface across runners)
from agvision.core.io.storage_service import upload_file, download_file, list_objects
from agvision.core.io.minio_integration import (
    ensure_model_registered_once,
    upload_run_artifacts,
)


# ============================== small utils ===================================

def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check (supports Event-like .is_set() or truthy flags)."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Any]:
    """
    Robust iterator:
      1) dataset.iter_samples() if available
      2) dataset.iter_images() if available
      3) iter(dataset) (incl. generators, lists)
      4) call dataset.__iter__() if it's a plain attribute function
    """
    try:
        if hasattr(dataset, "iter_samples"):
            return dataset.iter_samples()
        if hasattr(dataset, "iter_images"):
            return dataset.iter_images()
        try:
            return iter(dataset)
        except TypeError:
            it = getattr(dataset, "__iter__", None)
            if callable(it):
                return it()
            return iter([])
    except Exception:
        return iter([])


def _safe_str(x: object) -> str:
    """Make safe path segments from enums/objects."""
    try:
        val = getattr(x, "value", x)
    except Exception:
        val = x
    s = str(val)
    return s.replace(os.sep, "_").replace(":", "_").strip()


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



def _build_s3_artifacts_prefix(cfg: AppConfig, out_dir: Path) -> str:
    """
    Canonical S3 prefix aligned with upload_run_artifacts():
      <ARTIFACTS_PREFIX>/<Task>/<Domain>/<Benchmark>/<timestamp>/
    """
    base = os.getenv("ARTIFACTS_PREFIX", "agvision").rstrip("/")
    task = "Segmentation"
    domain = _resolve_domain(cfg)
    bench = _resolve_benchmark(cfg)
    ts = out_dir.name
    return f"{base}/{task}/{domain}/{bench}/{ts}"


def _out_dir(cfg: AppConfig) -> Path:
    """
    Standard run dir (consistent with DetectorRunner):
      agvision/core/eval/store.make_run_dir(cfg) decides the structure.
    """
    out = make_run_dir(cfg)
    p = Path(str(out))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _resolve_run_id(out_dir: Path) -> str:
    """RUN_ID from env or use the output directory leaf (timestamp)."""
    return os.getenv("RUN_ID") or out_dir.name


def _list_completed_image_ids(run_id: str) -> set[int]:
    """
    Resume scaffold: scan S3 artifacts namespace and collect IDs from overlay_<id>.png.
    """
    try:
        keys = list_objects(os.getenv("ARTIFACTS_BUCKET", "artifacts"), f"artifacts/{run_id}/")
    except Exception:
        return set()
    done: set[int] = set()
    for k in keys:
        tail = k.rsplit("/", 1)[-1]
        if tail.startswith("overlay_") and tail.endswith(".png"):
            mid = tail[len("overlay_"):-len(".png")]
            if mid.isdigit():
                done.add(int(mid))
    return done


# ========================= robust sample extraction ============================

def _extract_path_and_gt(sample: Any) -> Tuple[Optional[str], Optional[str], int]:
    """
    Robustly extract (img_path, gt_mask_path, sample_id) from different sample shapes.

    Supports:
      - dict with keys: path, id, and GT under one of:
        mask_path | gt_mask_path | mask | gt | seg_mask_path
      - tuple/list: (image, meta) or (..., meta, ...), where meta is a dict with same keys.

    Returns (img_path, gt_path, id). Missing values → (None/None/-1).
    """
    meta = None
    if isinstance(sample, dict):
        meta = sample
    elif isinstance(sample, (list, tuple)):
        # common shapes: (image, meta) or (image, meta, ...)
        if len(sample) >= 2 and isinstance(sample[1], dict):
            meta = sample[1]
        elif len(sample) >= 1 and isinstance(sample[0], dict):
            meta = sample[0]

    if not isinstance(meta, dict):
        return None, None, -1

    sid = int(meta.get("id", -1))
    img_path = meta.get("path") or meta.get("image_path") or meta.get("img_path")

    gt = (
        meta.get("mask_path")
        or meta.get("gt_mask_path")
        or meta.get("mask")
        or meta.get("gt")
        or meta.get("seg_mask_path")
    )
    return (str(img_path) if img_path else None,
            str(gt) if gt else None,
            sid)


# ============================ mask save utilities ==============================

def _to_uint8_mask(arr: np.ndarray) -> np.ndarray:
    """Convert a numeric mask to uint8 [0..255] for safe PNG writing."""
    if arr.dtype == np.bool_:
        return (arr.astype(np.uint8) * 255)
    uniq = np.unique(arr)
    if uniq.size <= 2 and set(uniq.tolist()).issubset({0, 1}):
        return (arr.astype(np.uint8) * 255)
    return np.clip(arr.astype(np.int32), 0, 255).astype(np.uint8)


def _save_mask(mask: Union[str, Path, np.ndarray, Image.Image], dst_dir: Path, stem: str) -> Path:
    """
    Persist (or reference) a predicted mask on disk and return its path.
    Accepts str/Path (already on disk), np.ndarray (H,W)/(H,W,1), or PIL.Image.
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


# =============================== model loading =================================

def _build_segmenter_from_script(cfg: AppConfig) -> Any:
    """
    Build a segmenter from a user script: models/<cfg.model.name>.py (default entry 'build').
    """
    import importlib.util
    extra = dict(getattr(cfg.model, "extra", {}) or {})
    entry_name = str(extra.get("entrypoint", "build"))
    script_path = Path(str(extra["script_path"])) if extra.get("script_path") \
        else (Path("models") / f"{cfg.model.name}.py")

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
    """
    ONNX-aware loader with robust fallback to original weights.
    """
    if cfg.model.format == ModelFormat.script:
        return _build_segmenter_from_script(cfg)

    weights_obj = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    if weights_obj is None:
        raise ValueError("Model weights/path not specified.")
    weights = Path(str(weights_obj)).expanduser().resolve()

    # Device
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

    # Try ONNX conversion if available
    if ModelConverter is not None:
        try:
            from inspect import signature
            conv = ModelConverter()
            candidate_kwargs = {
                "imgsz": imgsz,
                "opset": extra.get("opset", params.get("opset", None)),
                "simplify": bool(extra.get("simplify", params.get("simplify", True))),
                "dynamic": bool(extra.get("dynamic", params.get("dynamic", False))),
                "trusted": bool(extra.get("trusted", params.get("trusted", False))),
            }
            sig = signature(conv.ensure_onnx)
            allowed = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
            report = conv.ensure_onnx(weights, **allowed)
            if report.success and report.onnx and Path(report.onnx).exists():
                return load_segmenter({
                    "model_path": str(Path(report.onnx).as_posix()),
                    "device": device,
                    "imgsz": imgsz,
                    "conf_threshold": conf_thr,
                    "iou_threshold": iou_thr,
                    "mask_threshold": mask_thr,
                })
        except Exception as e:
            print(f"[WARN] ONNX conversion failed or unavailable: {e}")

    # Fallback: original weights
    return load_segmenter({
        "model_path": str(weights.as_posix()),
        "device": device,
        "imgsz": imgsz,
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
        "mask_threshold": mask_thr,
    })


# ================================= runner ======================================

class SegmenterRunner(BaseRunner):
    """
    Segmentation runner with:
      - Robust dataset sample parsing (dict or (image, meta) tuples)
      - Proper GT mask key discovery (mask_path/gt_mask_path/mask/gt/seg_mask_path)
      - ONNX-prefer loading (graceful fallback)
      - S3/MinIO integration:
          * optional one-time model registration
          * metrics.json upload to metrics/{run_id}/metrics.json
          * full run-dir upload to artifacts/... (if configured)
      - Returns run_id/run_dir for the UI download button
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        """
        Segmentation runner with:
        - Cloud-aware resume (local predictions/masks + MinIO markers)
        - Atomic predictions writing (Windows-friendly)
        - Config signature guard (auto-disables resume when config changes)
        - Standard metrics via compute_metrics_from_config
        """
        t0 = time.time()
        out_dir = _out_dir(cfg)
        preds_path = out_dir / "predictions.json"
        masks_dir = out_dir / "masks"
        

        # ---------------- Run identity & resume switches ----------------
        run_id = _resolve_run_id(out_dir)
        resume_enabled = os.getenv("RESUME_ENABLED", "true").lower() == "true"

        # Disable resume automatically if "prediction-affecting" config changed
        cfg_sig = compute_config_signature(cfg)
        if resume_enabled and should_disable_resume(out_dir, cfg_sig):
            resume_enabled = False
        write_config_signature(out_dir, cfg_sig)

        artifacts_bucket = os.getenv("ARTIFACTS_BUCKET", "artifacts")
        metrics_bucket = os.getenv("METRICS_BUCKET", "metrics")
        s3_prefix = _build_s3_artifacts_prefix(cfg, out_dir)


        # Pre-run model download (idempotent)
        try:
            model_name = getattr(cfg.model, "name", None)
            model_ver  = getattr(cfg.model, "version", None)
            local_w    = (getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None))
            if model_name and model_ver and local_w:
                key = f"models/{model_name}/{model_ver}/model.onnx"
                download_file(os.getenv("MODEL_BUCKET", "models"), key, Path(str(local_w)), skip_if_exists=True)
        except Exception as e:
            print(f"[WARN] pre-run model download skipped: {e}")

        # Discover already-completed IDs (local + S3). For segmentation we store masks,
        # so discover_done_ids will scan both overlays/ and masks/ subfolders.
        done_ids: set[str] = set()
        if resume_enabled:
            # Use both "id" and "image_id" to be robust across adapters
            ctx = ResumeContext(run_dir=out_dir, s3_bucket=artifacts_bucket, s3_prefix=s3_prefix, id_keys=["id", "image_id"])
            done_ids = discover_done_ids(ctx)

        # ---------------- Optional: one-time model registration ----------------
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
            print(f"[WARN] MinIO model registration skipped: {e}")

        # ---------------- (A) Eval-only path ----------------
        pred_json_path = getattr(cfg.eval, "params", {}).get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))

            # Build id -> GT path map robustly from dataset
            id_to_gt: Dict[int, Optional[Path]] = {}
            for s in _iter_samples(dataset):
                img_path, gt_path, sid = _extract_path_and_gt(s)
                if sid >= 0:
                    id_to_gt[sid] = Path(gt_path) if gt_path else None

            # Align pairs (only where GT exists)
            y_true_paths: List[Path] = []
            y_pred_paths: List[Path] = []
            for p in preds:
                sid = int(p.get("id", 0))
                gt = id_to_gt.get(sid)
                pr = Path(str(p.get("mask"))) if p.get("mask") else None
                if gt is not None and pr is not None and gt.exists() and pr.exists():
                    y_true_paths.append(gt)
                    y_pred_paths.append(pr)

            requested = list(getattr(cfg.eval, "metrics", []) or [])
            if not requested:
                raise ValueError("cfg.eval.metrics must be a non-empty list (e.g., ['miou','pixel_accuracy']).")
            extra = dict(getattr(cfg.eval, "params", {}) or {})

            metrics = compute_metrics_from_config(
                y_true_paths, y_pred_paths, requested=requested, params=extra
            )

            # metrics.json + upload
            metrics_path = out_dir / "metrics.json"
            metrics_path.write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
            try:
                upload_file(metrics_bucket, f"metrics/{run_id}/metrics.json", metrics_path)
            except Exception as e:
                print(f"[WARN] metrics upload failed: {e}")


            save_summary(out_dir, metrics, {
                "task": "Segmentation",
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
            })

            # Upload report.csv to metrics/{run_id}/report.csv
            try:
                upload_file(os.getenv("METRICS_BUCKET", "metrics"), f"metrics/{run_id}/report.csv", out_dir / "report.csv")
            except Exception as e:
                print(f"[WARN] report upload failed: {e}")

            # Optional: upload the whole run dir
            self._maybe_upload_artifacts(cfg, out_dir)

            return ensure_runner_result({
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(pred_json_path),
                    "runtime_sec": f"{time.time() - t0:.3f}",
                    "run_dir": str(out_dir),
                    "run_id": run_id,
                },
            })

        # ---------------- (B) Inference path ----------------
        model = _load_segmenter_with_onnx(cfg)
        bs = int(getattr(cfg.eval, "batch_size", 1) or 1)

        # Atomic, streaming predictions writer (Windows-friendly)
        writer = PredictionsWriter(preds_path)

        y_true_paths: List[Path] = []
        y_pred_paths: List[Path] = []

        batch: List[Any] = []  # samples can be dict or tuples
        metas: List[Tuple[Optional[str], Optional[str], int]] = []  # (img_path, gt_path, sid)

        def _flush_batch_streaming() -> None:
            """
            Run one batch, persist predicted masks, append to predictions.json atomically,
            and mark progress locally + in S3 (enables cross-machine resume).
            """
            if not batch:
                return

            # Prepare paths & metas
            paths: List[str] = []
            filtered_metas: List[Tuple[Optional[str], Optional[str], int]] = []
            for s in batch:
                img_path, gt_path, sid = _extract_path_and_gt(s)
                if img_path is None or sid < 0:
                    continue
                paths.append(img_path)
                filtered_metas.append((img_path, gt_path, sid))

            if not paths:
                return

            # Predict
            if hasattr(model, "predict_batch"):
                masks = list(model.predict_batch(paths))  # type: ignore
            else:
                masks = [model.predict(p) for p in paths]  # type: ignore

            if len(masks) != len(filtered_metas):
                raise RuntimeError("predict/predict_batch must return one mask per input.")

            # Persist masks, collect pairs for metrics, and build JSON records
            masks_dir.mkdir(parents=True, exist_ok=True)
            records: List[Dict[str, Any]] = []
            for (img_path, gt_path, sid), m in zip(filtered_metas, masks):
                pred_path = _save_mask(m, masks_dir, f"{sid:08d}")
                if gt_path and Path(gt_path).exists():
                    y_true_paths.append(Path(gt_path))
                    y_pred_paths.append(pred_path)
                records.append({
                    "id": int(sid),
                    "path": str(img_path),
                    "mask": str(pred_path),
                })

            # Append predictions atomically
            if records:
                writer.append_many(records)

            # Mark completion (local + S3) per-sample
            for _, _, sid in filtered_metas:
                sid_str = str(int(sid))
                try:
                    mark_done_local(out_dir, sid_str)  # creates overlays/overlay_<id>.png (tiny file)
                    if artifacts_bucket and s3_prefix:
                        mark_done_s3(artifacts_bucket, s3_prefix, sid_str)
                except Exception as e:
                    print(f"[WARN] failed to mark sample {sid_str} as done: {e}")

        # Main loop
        for sample in _iter_samples(dataset):
            if _is_cancelled(cancel_token):
                break
            # Resume: skip samples already processed
            try:
                sid_probe = _extract_path_and_gt(sample)[2]
                if resume_enabled and str(sid_probe) in done_ids:
                    continue
            except Exception:
                pass

            batch.append(sample)
            metas.append(_extract_path_and_gt(sample))
            if len(batch) >= bs:
                _flush_batch_streaming()
                batch.clear()
                metas.clear()

        if batch and not _is_cancelled(cancel_token):
            _flush_batch_streaming()

        # ---------------- Metrics ----------------
        requested = list(getattr(cfg.eval, "metrics", []) or [])
        if not requested:
            raise ValueError("cfg.eval.metrics must be a non-empty list (e.g., ['miou','pixel_accuracy']).")
        extra = dict(getattr(cfg.eval, "params", {}) or {})

        metrics = compute_metrics_from_config(
            y_true_paths, y_pred_paths, requested=requested, params=extra
        )

        # metrics.json + upload
        metrics_path = out_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        try:
            upload_file(metrics_bucket, f"metrics/{run_id}/metrics.json", metrics_path)
        except Exception as e:
            print(f"[WARN] metrics upload failed: {e}")

        # Upload full run dir (optional, handy snapshot)
        self._maybe_upload_artifacts(cfg, out_dir)

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "runtime_sec": f"{time.time() - t0:.3f}",
                "run_dir": str(out_dir),
                "run_id": run_id,
            },
        })

    # --------------------------- internals ---------------------------------

    @staticmethod
    def _flush_batch(model: Any,
                     batch: List[Any],
                     masks_dir: Path,
                     out_json: List[Dict[str, Any]],
                     y_true_paths: List[Path],
                     y_pred_paths: List[Path]) -> None:
        """
        Run a batch, normalize predictions to file paths, collect GT/pred pairs,
        and append rows to predictions.json buffer. Works with dict or (image, meta) tuples.
        """
        paths: List[str] = []
        metas: List[Tuple[Optional[str], Optional[str], int]] = []
        for s in batch:
            img_path, gt_path, sid = _extract_path_and_gt(s)
            if img_path is None or sid < 0:
                # Skip malformed entries instead of failing the whole batch
                continue
            paths.append(img_path)
            metas.append((img_path, gt_path, sid))

        if not paths:
            return  # nothing to do

        # Run model
        if hasattr(model, "predict_batch"):
            masks = list(model.predict_batch(paths))  # type: ignore
        else:
            masks = [model.predict(p) for p in paths]  # type: ignore

        if len(masks) != len(metas):
            raise RuntimeError("predict/predict_batch must return one mask per input.")

        # Normalize to file paths and collect
        masks_dir.mkdir(parents=True, exist_ok=True)
        for (img_path, gt_path, sid), m in zip(metas, masks):
            pred_path = _save_mask(m, masks_dir, f"{sid:08d}")
            if gt_path and Path(gt_path).exists():
                y_true_paths.append(Path(gt_path))
                y_pred_paths.append(pred_path)

            out_json.append({
                "id": int(sid),
                "path": str(img_path),
                "mask": str(pred_path),
            })

    def _maybe_upload_artifacts(self, cfg: AppConfig, out_dir: Path) -> None:
        """
        Upload the run directory to S3 if ARTIFACTS_* env is configured.
        """
        try:
            ctx = {
                "task": "Segmentation",
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
                "timestamp": out_dir.name,  # usually the timestamp leaf
            }
            upload_run_artifacts(out_dir, ctx)
        except Exception as e:
            print(f"[WARN] artifacts upload skipped: {e}")
