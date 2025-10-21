from __future__ import annotations

import json
import time
import importlib.util
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union
import numpy as np
import os
from PIL import Image

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.models.registry import load_segmenter
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.metrics.segmentation import compute_metrics_from_config

from core.eval.store import make_run_dir
from core.eval.reporter import save_predictions, save_summary

# New: ModelConverter orchestrator (prefer-ONNX conversion)
try:
    from core.convert.manager import ModelConverter
except Exception:
    ModelConverter = None  # graceful fallback if conversion manager missing

from agvision.core.io.storage_service import upload_file, download_file, list_objects
from agvision.core.io.minio_integration import ensure_model_registered_once, upload_run_artifacts

# ------------------------------- helpers --------------------------------------



def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check. Supports tokens with .is_set() or truthy flags."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """
    Robust iterator helper:
      - prefer dataset.iter_samples()
      - then dataset.iter_images()
      - then try iter(dataset)
      - if dataset defines __iter__ as attribute that is a callable, call it
    Returns an iterator of sample dicts/tuples consistent with tests.
    """
    try:
        if hasattr(dataset, "iter_samples"):
            return dataset.iter_samples()
        if hasattr(dataset, "iter_images"):
            return dataset.iter_images()
        # try standard iterator protocol (works for lists/generators)
        try:
            return iter(dataset)
        except TypeError:
            # Some MagicMocks assign __iter__ as a plain attribute that needs calling
            it = getattr(dataset, "__iter__", None)
            if callable(it):
                return it()
            return iter([])
    except Exception:
        return iter([])


def _image_ids(dataset: Any) -> List[int]:
    """
    Robust extraction of image ids from various dataset shapes.

    Try order:
      1. dataset.image_ids() -> list-like
      2. dataset.coco_gt().getImgIds() -> list-like (COCO)
      3. iterate samples from _iter_samples(dataset):
         - sample can be dict with 'id'
         - or tuple/list (image, meta) where meta is dict with 'id'
    Returns list[int] (possibly empty).
    """
    # 1) explicit image_ids method
    if hasattr(dataset, "image_ids"):
        try:
            xs = dataset.image_ids()
            return xs if isinstance(xs, list) else list(xs)
        except Exception:
            pass

    # 2) COCO-style accessor
    if hasattr(dataset, "coco_gt"):
        try:
            coco = dataset.coco_gt()
            if coco is not None and hasattr(coco, "getImgIds"):
                return list(coco.getImgIds())
        except Exception:
            pass

    # 3) iterate samples and extract ids
    out: List[int] = []
    for s in _iter_samples(dataset):
        try:
            # dict-like sample: {"id": ...}
            if isinstance(s, dict) and "id" in s:
                out.append(int(s["id"]))
                continue

            # tuple/list-like: (image, meta) or (image, meta, ...)
            if isinstance(s, (list, tuple)) and len(s) >= 2:
                meta = s[1]
                if isinstance(meta, dict) and "id" in meta:
                    out.append(int(meta["id"]))
                    continue

            # fallback: if first element is a dict with 'id' (some variants)
            if isinstance(s, (list, tuple)) and len(s) >= 1 and isinstance(s[0], dict) and "id" in s[0]:
                out.append(int(s[0]["id"]))
                continue
        except Exception:
            # ignore malformed samples
            continue

    return out

def _safe_str(x: object) -> str:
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




def _out_dir(cfg: AppConfig) -> Path:
    """
    Resolve the output directory:

    Priority:
      1) Respect cfg.eval.params['out_dir'] if provided.
      2) Try reporter.make_run_dir() with modern or legacy signatures.
      3) Fallback to: <runs_root>/<Task>/<domain>/<benchmark>/<timestamp-like stub>

    Always avoids double 'runs/' and ensures the directory exists.
    """
    params = getattr(cfg.eval, "params", {}) if hasattr(cfg, "eval") else {}
    user_out = params.get("out_dir")
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ---- Try reporter.make_run_dir with multiple signatures ----
    rel: Path | None = None
    try:
        # Newer API: make_run_dir(task, domain, benchmark)
        rel = Path(make_run_dir("Segmentation", cfg.domain.value, cfg.benchmark_name))  # type: ignore[arg-type]
    except TypeError:
        try:
            # Legacy API: make_run_dir() returns a relative path
            rel = Path(make_run_dir())  # type: ignore[misc]
        except Exception:
            rel = None

    # ---- Fallback if reporter API is not as expected ----
    if rel is None:
        # Minimal deterministic fallback (no real timestamp; fine for tests)
        rel = Path("runs") / "Segmentation" / str(cfg.domain.value) / str(cfg.benchmark_name) / "test"

    # Avoid "runs/runs/*" if reporter already prefixed it
    if not rel.is_absolute() and rel.parts and rel.parts[0].lower() == "runs":
        rel = Path(*rel.parts[1:])

    out = rel if rel.is_absolute() else (cfg.paths.runs_root / rel)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _dynamic_import(script_path: Path) -> Any:
    """
    Import a Python module from a filesystem path.

    The module is expected to expose a callable entrypoint (default: 'build')
    that returns a segmenter implementing either:
      - predict_batch(paths: List[str]) -> List[MaskLike]
      - predict(path: str) -> MaskLike

    MaskLike:
      - str | Path                         # path to an EXISTING saved mask file
      - np.ndarray (H,W) or (H,W,1)       # in-memory mask
      - PIL.Image.Image                   # in-memory mask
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


def _build_segmenter_from_script(cfg: AppConfig) -> Any:
    """
    Build a segmenter from a user script.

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


def _load_segmenter(cfg: AppConfig) -> Any:
    """
    Backwards-compatible loader that uses registry loaders (no ONNX conversion).
    Kept for compatibility; newer flow uses _load_segmenter_with_onnx.
    """
    fmt = cfg.model.format

    if fmt == ModelFormat.script:
        return _build_segmenter_from_script(cfg)

    # Registry-backed loaders (e.g., '.onnx' -> core.models.onnx_segmenter)
    weights = (getattr(cfg.model, "weights", None) or cfg.model.path)
    weights = Path(str(weights)).as_posix()

    device = (cfg.eval.device or "cpu").lower()
    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 640)) or 640)

    # Thresholds: model.* overrides eval.params.*
    params = dict(getattr(cfg.eval, "params", {}) or {})
    conf_thr = float(getattr(cfg.model, "conf_threshold", params.get("conf_threshold", 0.25)) or 0.25)
    iou_thr  = float(getattr(cfg.model, "iou_threshold",  params.get("iou_threshold",  0.50)) or 0.50)
    mask_thr = float(getattr(cfg.model, "mask_threshold", params.get("mask_threshold", 0.50)) or 0.50)

    return load_segmenter({
        "model_path": weights,
        "device": device,
        "imgsz": imgsz,
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
        "mask_threshold": mask_thr,
    })



def _load_segmenter_with_onnx(cfg: AppConfig) -> Any:
    """
    ONNX-aware loader with robust error handling.
    """
    print("[DEBUG _load_segmenter_with_onnx] START")
    
    # 1) script plugin (unchanged)
    if cfg.model.format == ModelFormat.script:
        print("[DEBUG] Using script format")
        return _build_segmenter_from_script(cfg)

    # Resolve weights/path
    weights_obj = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    if weights_obj is None:
        raise ValueError("Model weights/path not specified")
    weights = Path(str(weights_obj)).expanduser().resolve()
    print(f"[DEBUG] Model weights: {weights}")

    # Device + params
    device_raw = getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu"
    try:
        import torch
        device = "cuda:0" if torch.cuda.is_available() and str(device_raw).lower() == "auto" else str(device_raw)
    except Exception:
        device = str(device_raw)

    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 640)) or 640)
    params = getattr(cfg.eval, "params", {}) or {}
    extra = getattr(cfg.model, "extra", {}) or {}
    
    conf_thr = float(getattr(cfg.model, "conf_threshold", params.get("conf_threshold", 0.25)) or 0.25)
    iou_thr = float(getattr(cfg.model, "iou_threshold", params.get("iou_threshold", 0.50)) or 0.50)
    mask_thr = float(getattr(cfg.model, "mask_threshold", params.get("mask_threshold", 0.50)) or 0.50)

    # Try ModelConverter with robust error handling
    if ModelConverter is not None:
        print("[DEBUG] Attempting ONNX conversion")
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
            
            print(f"[DEBUG] Calling ensure_onnx with: {allowed}")
            report = conv.ensure_onnx(weights, **allowed)
            print(f"[DEBUG] Conversion report: success={report.success}")

            if report.success and report.onnx:
                onnx_path = Path(report.onnx)
                if onnx_path.exists():
                    print(f"[DEBUG] Loading ONNX: {onnx_path}")
                    model = load_segmenter({
                        "model_path": str(onnx_path.as_posix()),
                        "device": device,
                        "imgsz": imgsz,
                        "conf_threshold": conf_thr,
                        "iou_threshold": iou_thr,
                        "mask_threshold": mask_thr,
                    })
                    print(f"[DEBUG] ONNX model loaded successfully")
                    return model

        except SystemExit as se:
            print(f"[CRITICAL] sys.exit() caught during conversion: {se.code}")
            # Continue to fallback
        except Exception as e:
            import traceback
            print(f"[ERROR] Conversion failed: {e}")
            traceback.print_exc()

    # Fallback to original weights
    print(f"[DEBUG] Loading original weights: {weights}")
    model = load_segmenter({
        "model_path": str(weights.as_posix()),
        "device": device,
        "imgsz": imgsz,
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
        "mask_threshold": mask_thr,
    })
    print(f"[DEBUG] Model loaded")
    return model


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


# Add helper functions for run_id and resume
def _resolve_run_id(out_dir: Path) -> str:
    return os.getenv("RUN_ID") or out_dir.name

def _list_completed_image_ids(run_id: str) -> set[int]:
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

class SegmenterRunner(BaseRunner):
    """
    AppConfig-native segmentation runner.

    Metrics policy:
      - Computes exactly the metrics listed in cfg.eval.metrics via compute_metrics_from_config.
      - If cfg.eval.metrics is empty/missing -> ValueError (defaults live in defaults.py).

    Plugin flexibility:
      - Model may return mask file paths OR in-memory masks (np.ndarray/PIL).
      - Runner normalizes by saving masks when needed and writes predictions.json.
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0 = time.time()
        out_dir = _out_dir(cfg)
        preds_path = out_dir / "predictions.json"
        masks_dir = out_dir / "masks"

        # Resolve run_id and resume settings
        run_id = _resolve_run_id(out_dir)
        resume_enabled = os.getenv("RESUME_ENABLED", "true").lower() == "true"
        already_done = _list_completed_image_ids(run_id) if resume_enabled else set()

        # MinIO: one-time model registration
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

        # --------- (A) Eval-only: use precomputed predictions ----------
        pred_json_path = getattr(cfg.eval, "params", {}).get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))

            # Build id -> GT path map from dataset
            id_to_gt: Dict[int, Optional[Path]] = {}
            for s in _iter_samples(dataset):
                sid = int(s.get("id", 0))
                gt = s.get("mask_path") or s.get("gt_mask_path")
                id_to_gt[sid] = Path(str(gt)) if gt else None

            # Align pairs (only where GT exists)
            y_true_paths: List[Path] = []
            y_pred_paths: List[Path] = []
            for p in preds:
                sid = int(p.get("id", 0))
                gt = id_to_gt.get(sid)
                pr = Path(str(p.get("mask"))) if p.get("mask") else None
                if gt is not None and pr is not None:
                    y_true_paths.append(gt)
                    y_pred_paths.append(pr)

            requested = list(getattr(cfg.eval, "metrics", []) or [])
            if not requested:
                raise ValueError("cfg.eval.metrics must be a non-empty list (e.g., ['miou','pixel_accuracy']).")
            extra = dict(getattr(cfg.eval, "params", {}) or {})

            # IMPORTANT: pass params=extra (do not unpack)
            metrics = compute_metrics_from_config(
                y_true_paths, y_pred_paths, requested=requested, params=extra
            )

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
        model = _load_segmenter_with_onnx(cfg)
        bs = int(getattr(cfg.eval, "batch_size", 1) or 1)

        all_preds: List[Dict[str, Any]] = []
        y_true_paths: List[Path] = []
        y_pred_paths: List[Path] = []

        batch: List[Dict[str, Any]] = []
        for sample in _iter_samples(dataset):
            if _is_cancelled(cancel_token):
                break
            if resume_enabled and int(sample.get("id", -1)) in already_done:
                continue
            batch.append(sample)
            if len(batch) >= bs:
                self._flush_batch(model, batch, masks_dir, all_preds, y_true_paths, y_pred_paths, run_id=run_id)
                batch.clear()

        if batch and not _is_cancelled(cancel_token):
            self._flush_batch(model, batch, masks_dir, all_preds, y_true_paths, y_pred_paths, run_id=run_id)

        preds_path.write_text(json.dumps(all_preds, ensure_ascii=False), encoding="utf-8")

        requested = list(getattr(cfg.eval, "metrics", []) or [])
        if not requested:
            raise ValueError("cfg.eval.metrics must be a non-empty list (e.g., ['miou','pixel_accuracy']).")
        extra = dict(getattr(cfg.eval, "params", {}) or {})

        # IMPORTANT: pass params=extra (not **extra)
        metrics = compute_metrics_from_config(
            y_true_paths, y_pred_paths, requested=requested, params=extra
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

    @staticmethod
    def _flush_batch(model: Any, batch: List[Dict[str, Any]], masks_dir: Path,
                     out_json: List[Dict[str, Any]], y_true_paths: List[Path],
                     y_pred_paths: List[Path], run_id: str | None = None) -> None:
        """
        Run a batch, normalize predictions to file paths, collect GT/pred pairs,
        and append rows to predictions.json buffer.
        """
        paths = [str(s["path"]) for s in batch]

        # run model
        if hasattr(model, "predict_batch"):
            masks = list(model.predict_batch(paths))  # type: ignore[assignment]
        else:
            masks = [model.predict(p) for p in paths]  # type: ignore[attr-defined]

        if len(masks) != len(batch):
            raise RuntimeError("predict/predict_batch must return one mask per input.")

        # normalize to file paths and collect
        masks_dir.mkdir(parents=True, exist_ok=True)
        for s, m in zip(batch, masks):
            sid = int(s.get("id", 0))
            pred_path = _save_mask(m, masks_dir, f"{sid:08d}")  # ensures a real file path
            gt = s.get("mask_path") or s.get("gt_mask_path")

            if gt:
                y_true_paths.append(Path(str(gt)))
                y_pred_paths.append(pred_path)

            out_json.append({
                "id": sid,
                "path": str(s["path"]),
                "mask": str(pred_path),
            })

    def _maybe_upload_artifacts(self, cfg: AppConfig, out_dir: Path) -> None:
        """
        Upload the run directory to S3 if ARTIFACTS_* env is configured.
        """
        try:
            ts = out_dir.name  # timestamp leaf
            ctx = {
                "task": "Segmentation",
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
                "timestamp": ts,
            }
            upload_run_artifacts(out_dir, ctx)
        except Exception as e:
            print(f"[WARN] artifacts upload skipped: {e}")