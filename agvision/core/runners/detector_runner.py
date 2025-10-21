from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Optional

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.eval.store import make_run_dir
from agvision.core.eval.reporter import save_predictions, save_summary
from agvision.core.metrics.detection import compute_metrics_from_config

# Prefer-ONNX conversion orchestrator (optional; keep graceful fallback)
try:
    from agvision.core.convert.manager import ModelConverter  # noqa: F401
except Exception:
    ModelConverter = None  # type: ignore[assignment]

# Detector registry loader (optional, depending on your registry module)
try:
    from agvision.core.models.registry import load_detector as _registry_load_detector  # noqa: F401
except Exception:
    _registry_load_detector = None  # type: ignore[assignment]

# S3/MinIO integration (exact same surface as classifier/segmenter)
from agvision.core.io.storage_service import upload_file, download_file, list_objects
from agvision.core.io.minio_integration import (
    ensure_model_registered_once,
    upload_run_artifacts,
)

# Optional class_map parsing (JSON/YAML)
try:
    import yaml  # used only if a mapping file is YAML
except Exception:  # pragma: no cover
    yaml = None


# ============================== helpers =======================================

def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check. Supports tokens with .is_set() or truthy flags."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """Normalized iteration over dataset adapters."""
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    if hasattr(dataset, "iter_images"):
        return dataset.iter_images()
    return iter(dataset)


def _image_ids(dataset: Any) -> List[int]:
    """Collect image ids for metrics alignment (COCO-style if available)."""
    if hasattr(dataset, "image_ids"):
        xs = dataset.image_ids()
        return xs if isinstance(xs, list) else list(xs)
    if hasattr(dataset, "coco_gt"):
        try:
            coco = dataset.coco_gt()
            return list(coco.getImgIds()) if coco is not None else []
        except Exception:
            return []
    try:
        return [int(s["id"]) for s in _iter_samples(dataset)]
    except Exception:
        return []


def _out_dir(cfg: AppConfig) -> Path:
    """Create standard run directory via reporter.make_run_dir (already used across project)."""
    return make_run_dir(cfg)


def _safe_str(x: object) -> str:
    """Render enums/objects to clean path segments (no os.sep/colon)."""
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


def _resolve_run_id(out_dir: Path) -> str:
    """RUN_ID from env or out_dir leaf (timestamp)."""
    return os.getenv("RUN_ID") or out_dir.name


def _list_completed_image_ids(run_id: str) -> set[int]:
    """
    Resume scaffold:
      query S3 for keys under artifacts/{run_id}/ and parse overlay_<id>.png
      (enable once you actually upload per-sample overlays during the run).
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


# ------------------------- class-map normalization ----------------------------

def _read_mapping_file(path: Path) -> Dict[int, int]:
    """
    Read a mapping file (JSON/YAML).
    Expected: { <dataset_category_id>: <model_class_index>, ... }
    """
    text = path.read_text(encoding="utf-8")
    data: Any
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    elif path.suffix.lower() in {".yml", ".yaml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read a YAML class_map file. Install pyyaml.")
        data = yaml.safe_load(text)
    else:
        # Try JSON first, then YAML
        try:
            data = json.loads(text)
        except Exception:
            if yaml is None:
                raise
            data = yaml.safe_load(text)

    if isinstance(data, list):
        return {int(i): int(v) for i, v in enumerate(data)}
    if isinstance(data, dict):
        return {int(k): int(v) for k, v in data.items()}
    raise ValueError(f"Unsupported mapping content in {path}: {type(data)!r}")


def _normalize_class_map(cfg: AppConfig) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Returns (dataset->model, model->dataset) maps based on cfg.dataset.class_map.
    Accepts dict/list/inline JSON|YAML/string path.
    """
    raw = getattr(cfg.dataset, "class_map", None)
    if raw in (None, {}, []):
        return {}, {}
    # dict/list inline
    if isinstance(raw, dict):
        d2m = {int(k): int(v) for k, v in raw.items()}
    elif isinstance(raw, list):
        d2m = {int(i): int(v) for i, v in enumerate(raw)}
    else:
        # path or inline string
        s = str(raw).strip()
        if s and s[0] in "{[":
            try:
                try:
                    obj = json.loads(s)
                except Exception:
                    if yaml is None:  # pragma: no cover
                        raise
                    obj = yaml.safe_load(s)
                if isinstance(obj, dict):
                    d2m = {int(k): int(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    d2m = {int(i): int(v) for i, v in enumerate(obj)}
                else:
                    raise ValueError("Unsupported inline class_map.")
            except Exception as e:
                raise ValueError(f"Failed to parse inline class_map: {s!r}") from e
        else:
            p = Path(s)
            if not p.is_absolute():
                root = Path(str(getattr(cfg.dataset, "root", "."))).expanduser().resolve()
                p = (root / p).resolve()
            if not p.exists():
                raise FileNotFoundError(f"class_map file not found: {p}")
            d2m = _read_mapping_file(p)

    m2d: Dict[int, int] = {}
    for d_id, m_id in d2m.items():
        m2d[int(m_id)] = int(d_id)
    return d2m, m2d


# ========================== detector building/loading ==========================

def _dynamic_detector_from_script(cfg: AppConfig):
    """
    Build a detector from a user Python script (models/<name>.py) with entrypoint 'build' (default)
    or cfg.model.extra['entrypoint'].
    """
    from importlib.util import spec_from_file_location, module_from_spec
    extra = dict(getattr(cfg.model, "extra", {}) or {})
    script_path = Path(str(extra.get("script_path") or (Path("models") / f"{cfg.model.name}.py")))
    spec = spec_from_file_location(script_path.stem, script_path.resolve())
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import detector script: {script_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[arg-type]
    entry = getattr(module, str(extra.get("entrypoint", "build")))
    return entry(cfg)


def _build_detector_registry(cfg: AppConfig):
    """Legacy/registry loader without ONNX preference (kept for fallback)."""
    if cfg.model.format == ModelFormat.script:
        return _dynamic_detector_from_script(cfg)
    if _registry_load_detector is None:
        raise NotImplementedError("No registry loader available for detectors.")

    params = getattr(cfg.eval, "params", {}) or {}
    w = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    iou_thr = float(params.get("iou_threshold", params.get("nms_iou", 0.45)))
    conf_thr = float(params.get("conf_threshold", 0.25))

    return _registry_load_detector({
        "model_path": str(Path(str(w)).as_posix()) if w else "",
        "device": getattr(cfg.eval, "device", "cpu"),
        "imgsz": int(getattr(cfg.model, "imgsz", 640) or 640),
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
    })


def _load_detector_with_onnx(cfg: AppConfig):
    """
    Prefer-ONNX load path:
      * script → dynamic
      * else try ModelConverter.ensure_onnx(...)
      * else fall back to original weights via registry
    """
    if cfg.model.format == ModelFormat.script:
        return _dynamic_detector_from_script(cfg)
    if _registry_load_detector is None:
        raise NotImplementedError("No registry loader available for detectors.")

    # Resolve weights
    weights_obj = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    if weights_obj is None:
        raise ValueError("Model weights/path not specified (cfg.model.weights/path).")
    weights = Path(str(weights_obj)).expanduser().resolve()

    # Device
    device_raw = getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu"
    try:
        import torch
        device = "cuda:0" if (str(device_raw).lower() == "auto" and torch.cuda.is_available()) else str(device_raw)
    except Exception:
        device = str(device_raw)

    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 640)) or 640)
    params = getattr(cfg.eval, "params", {}) or {}
    extra = dict(getattr(cfg.model, "extra", {}) or {})

    iou_thr = float(params.get("iou_threshold", params.get("nms_iou", 0.45)))
    conf_thr = float(params.get("conf_threshold", 0.25))

    # Try ONNX conversion (if manager available)
    if ModelConverter is not None:
        try:
            conv = ModelConverter()
            report = conv.ensure_onnx(
                weights,
                imgsz=imgsz,
                opset=extra.get("opset", params.get("opset", None)),
                simplify=bool(extra.get("simplify", params.get("simplify", True))),
                dynamic=bool(extra.get("dynamic", params.get("dynamic", False))),
                trusted=bool(extra.get("trusted", params.get("trusted", False))),
            )
            if report.success and report.onnx and Path(report.onnx).exists():
                return _registry_load_detector({
                    "model_path": str(Path(report.onnx).as_posix()),
                    "device": device,
                    "imgsz": imgsz,
                    "conf_threshold": conf_thr,
                    "iou_threshold": iou_thr,
                })
        except Exception as e:  # non-fatal
            print(f"[WARN] ONNX conversion failed or unavailable: {e}")

    # Fallback: original weights
    return _registry_load_detector({
        "model_path": str(weights.as_posix()),
        "device": device,
        "imgsz": imgsz,
        "conf_threshold": conf_thr,
        "iou_threshold": iou_thr,
    })


# ================================ runner =======================================

def _flush_batch(model: Any,
                 batch: List[Dict[str, Any]],
                 metas: List[Dict[str, Any]],
                 out: List[Dict[str, Any]],
                 model_to_dataset_cls: Dict[int, int] | None = None) -> None:
    """
    Batch through the detector (batch-only API), append COCO-format predictions.

    Model contract:
      predict_batch(paths) -> List[List[(x1, y1, x2, y2, score, cls_id)]]
    """
    m2d = model_to_dataset_cls or {}
    paths = [str(sample["path"]) for sample in batch]
    for dets, meta in zip(model.predict_batch(paths), metas):
        img_id = int(meta["id"])
        for (x1, y1, x2, y2, score, cls_id) in dets:
            cls_id = int(cls_id)
            ds_cat = int(m2d.get(cls_id, cls_id))  # model class -> dataset category
            out.append({
                "image_id": img_id,
                "category_id": ds_cat,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],  # COCO [x,y,w,h]
                "score": float(score),
            })


class DetectorRunner(BaseRunner):
    """
    Detection runner with MinIO integration:
      * Optional pre-run model download by key
      * One-time model registration (idempotent)
      * Post-run metrics.json upload and run artifacts upload
      * Resume scaffold (if you upload per-sample overlays during run)
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        # ---------------- paths / ids ----------------
        run_dir = _out_dir(cfg)
        img_ids = _image_ids(dataset)

        run_id = _resolve_run_id(run_dir)
        resume_enabled = os.getenv("RESUME_ENABLED", "true").lower() == "true"
        already_done = _list_completed_image_ids(run_id) if resume_enabled else set()

        # ---------------- pre-run: model sync (optional) ----------------
        # If you want 1:1 with the spec: pull model by key if local weights missing.
        try:
            model_name = getattr(cfg.model, "name", None)
            model_ver = getattr(cfg.model, "version", None)
            local_weights = (getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None))
            if model_name and model_ver and local_weights:
                key = f"models/{model_name}/{model_ver}/model.onnx"
                download_file(os.getenv("MODEL_BUCKET", "models"), key, Path(str(local_weights)), skip_if_exists=True)
        except Exception as e:
            print(f"[WARN] pre-run model download skipped: {e}")

        # ---------------- one-time model registration -------------------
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

        # ---------------- eval-only path ----------------
        params = getattr(cfg.eval, "params", {}) or {}
        requested = list(getattr(cfg.eval, "metrics", []) or [])
        strict = bool(params.get("metrics_strict", True))

        preds_cfg = params.get("predictions_json")
        if preds_cfg:
            preds_path = str(preds_cfg)
        else:
            # --------------- inference path ---------------
            model = _load_detector_with_onnx(cfg)
            if not hasattr(model, "predict_batch"):
                raise TypeError("Detector model must implement predict_batch(paths) -> list-of-detections per sample.")

            # Build class maps once (dataset<->model)
            _, model_to_dataset = _normalize_class_map(cfg)

            bs = int(getattr(cfg.eval, "batch_size", 1) or 1)
            preds_coco: List[Dict[str, Any]] = []
            batch: List[Dict[str, Any]] = []
            metas: List[Dict[str, Any]] = []

            for sample in _iter_samples(dataset):
                if _is_cancelled(cancel_token):
                    break
                # Resume strategy (effective only if you upload per-sample overlays during run)
                if resume_enabled and int(sample.get("id", -1)) in already_done:
                    continue

                metas.append({"id": int(sample["id"])})
                batch.append(sample)
                if len(batch) >= bs:
                    _flush_batch(model, batch, metas, preds_coco, model_to_dataset_cls=model_to_dataset)
                    # --- OPTIONAL: per-batch/per-sample overlay upload (enable if you generate them) ---
                    # for m in metas:
                    #     img_id = int(m["id"])
                    #     overlay_path = generate_overlay_for(img_id)  # your function to draw/save overlay
                    #     if overlay_path and Path(overlay_path).exists():
                    #         key = f"artifacts/{run_id}/{img_id // 1000}/overlay_{img_id}.png"
                    #         try:
                    #             upload_file(os.getenv("ARTIFACTS_BUCKET", "artifacts"), key, overlay_path)
                    #         except Exception as e:
                    #             print(f"[WARN] overlay upload failed for id={img_id}: {e}")
                    batch.clear()
                    metas.clear()

            if batch and not _is_cancelled(cancel_token):
                _flush_batch(model, batch, metas, preds_coco, model_to_dataset_cls=model_to_dataset)
                # (same optional overlay block could be here)

            # Persist predictions (COCO format) in the run dir
            preds_path = save_predictions(run_dir, preds_coco)

        # ---------------- metrics ----------------
        metrics = compute_metrics_from_config(
            dataset, preds_path, img_ids, requested=requested, strict=strict
        )

        # Keep the classic reporter summary (CSV/JSON/etc.)
        save_summary(run_dir, metrics, {
            "task": getattr(cfg.task, "value", "Detection"),
            "domain": _resolve_domain(cfg),
            "benchmark": _resolve_benchmark(cfg),
        })

        # Write a canonical metrics.json (handy for S3)
        metrics_path = Path(run_dir) / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")

        # Upload metrics.json to metrics/{run_id}/metrics.json
        try:
            metrics_key = f"metrics/{run_id}/metrics.json"
            upload_file(os.getenv("METRICS_BUCKET", "metrics"), metrics_key, metrics_path)
        except Exception as e:
            print(f"[WARN] metrics upload failed: {e}")

        # Upload the whole run dir as artifacts (nice complete snapshot)
        try:
            ctx = {
                "task": "Detection",
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
                "timestamp": run_dir.name,  # usually your timestamp leaf
            }
            upload_run_artifacts(run_dir, ctx)
        except Exception as e:
            print(f"[WARN] artifacts upload skipped: {e}")

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "run_dir": str(run_dir),
            },
        })
