from __future__ import annotations

import json
import os
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import time

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.metrics.detection import compute_metrics_from_config
from agvision.core.eval.reporter import save_summary

# Object Storage (MinIO/S3)
from agvision.core.io.minio_integration import ensure_model_registered_once, upload_run_artifacts
from agvision.core.io.storage_service import upload_file, download_file

# Unified incremental engine (single contract)
from agvision.core.eval.incremental_core import run_incremental

# Optional registry loader
try:
    from agvision.core.models.registry import load_detector as _registry_load_detector  # noqa: F401
except Exception:  # pragma: no cover
    _registry_load_detector = None  # type: ignore[misc]

# Optional ONNX conversion manager
try:
    from agvision.core.convert.manager import ModelConverter  # type: ignore
except Exception:
    ModelConverter = None  # type: ignore

# Optional YAML (only if class_map is a YAML file/string)
try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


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
    return "Detection"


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


def _resolve_run_id(out_dir: Path) -> str:
    """Use RUN_ID from env when provided; otherwise the out_dir leaf (timestamp)."""
    return os.getenv("RUN_ID") or out_dir.name


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """Adapter-agnostic iteration over samples/images."""
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    if hasattr(dataset, "iter_images"):
        return dataset.iter_images()
    return iter(dataset)


def _image_ids(dataset: Any) -> List[int]:
    """
    Resolve image ids for metrics alignment (COCO-style if available).
    Tries dataset.image_ids(), then dataset.coco_gt().getImgIds(), then per-sample 'id'.
    """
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


# -------------------------- class map normalization ----------------------------

def _read_mapping_file(path: Path) -> Dict[int, int]:
    """Read a mapping file (JSON/YAML). Expected: {dataset_cat_id: model_cls_idx}."""
    text = path.read_text(encoding="utf-8")
    data: Any
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    elif path.suffix.lower() in {".yml", ".yaml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read a YAML class_map file. Install pyyaml.")
        data = yaml.safe_load(text)
    else:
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
    if isinstance(raw, dict):
        d2m = {int(k): int(v) for k, v in raw.items()}
    elif isinstance(raw, list):
        d2m = {int(i): int(v) for i, v in enumerate(raw)}
    else:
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


# ---------------------- detector loading (ONNX-first) --------------------------

def _dynamic_detector_from_script(cfg: AppConfig) -> Any:
    """
    Build a detector via user script.
    Lookup: cfg.model.extra['script_path'] or models/<cfg.model.name>.py
    Entrypoint: cfg.model.extra['entrypoint'] or 'build'
    """
    extra = dict(getattr(cfg.model, "extra", {}) or {})
    entry_name = str(extra.get("entrypoint", "build"))
    script_path = Path(str(extra["script_path"])) if extra.get("script_path") else (Path("models") / f"{cfg.model.name}.py")

    sp = script_path.expanduser().resolve()
    if not sp.exists():
        raise FileNotFoundError(f"Script plugin not found: {sp}")
    spec = importlib.util.spec_from_file_location(sp.stem, sp)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for: {sp}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[assignment]

    if not hasattr(module, entry_name):
        raise AttributeError(f"Entrypoint '{entry_name}' not found in {script_path}.")
    return getattr(module, entry_name)(cfg)


def _load_detector_with_onnx(cfg: AppConfig) -> Any:
    """
    ONNX-first loader for detection:
      1) script plugin → build dynamically
      2) ModelConverter.ensure_onnx(...) → load ONNX via registry
      3) fallback → load original weights via registry
    """
    if cfg.model.format == ModelFormat.script:
        return _dynamic_detector_from_script(cfg)
    if _registry_load_detector is None:
        raise NotImplementedError("No detector registry loader is available.")

    weights_obj = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
    if weights_obj is None:
        raise ValueError("Model weights/path not specified in cfg.model (weights/path).")
    weights = Path(str(weights_obj)).expanduser().resolve()

    device_raw = getattr(cfg.model, "device", None) or getattr(cfg.eval, "device", None) or "cpu"
    try:
        import torch  # type: ignore
        device = "cuda:0" if str(device_raw).lower() == "auto" and torch.cuda.is_available() else str(device_raw)
    except Exception:
        device = str(device_raw)

    imgsz = int(getattr(cfg.model, "imgsz", getattr(cfg.dataset, "input_size", 640)) or 640)
    params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
    extra = getattr(cfg.model, "extra", {}) or {}
    iou_thr = float(params.get("iou_threshold", params.get("nms_iou", 0.45)))
    conf_thr = float(params.get("conf_threshold", 0.25))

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
                "task": "detect",
            }
            allowed = {k: v for k, v in candidate_kwargs.items() if k in signature(conv.ensure_onnx).parameters}
            report = conv.ensure_onnx(weights, **allowed)
            if getattr(report, "success", False) and getattr(report, "onnx", None):
                return _registry_load_detector(
                    {
                        "model_path": Path(report.onnx).as_posix(),
                        "device": device,
                        "imgsz": imgsz,
                        "conf_threshold": conf_thr,
                        "iou_threshold": iou_thr,
                    }
                )
        except Exception:
            pass  # fallback

    return _registry_load_detector(
        {
            "model_path": weights.as_posix(),
            "device": device,
            "imgsz": imgsz,
            "conf_threshold": conf_thr,
            "iou_threshold": iou_thr,
        }
    )


# ------------------------------ helpers (COCO) ---------------------------------

def _flatten_to_coco(pred_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert per-sample {"id","detections":[x1,y1,x2,y2,score,cat]} into COCO-style list.
    COCO bbox format is [x, y, w, h].
    """
    coco: List[Dict[str, Any]] = []
    for rec in pred_records:
        img_id = int(rec.get("id", -1))
        for x1, y1, x2, y2, score, cat in rec.get("detections", []):
            x1f, y1f, x2f, y2f = float(x1), float(y1), float(x2), float(y2)
            coco.append(
                {
                    "image_id": img_id,
                    "category_id": int(cat),
                    "bbox": [x1f, y1f, x2f - x1f, y2f - y1f],
                    "score": float(score),
                }
            )
    return coco


# --------------------------------- runner --------------------------------------

class DetectorRunner(BaseRunner):
    """
    Detection runner aligned with incremental_core:
      • Progress emits after each real inference batch (smooth 0→99%).
      • ONNX-first loading (graceful fallback).
      • Eval-only or full inference flow.
      • Metrics computed from COCO-flat predictions.
      • Artifacts + metrics uploads unchanged.
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0_total = time.time()
        out_dir = _out_dir(cfg)
        rid_fallback = _resolve_run_id(out_dir)  # only if incremental doesn't return run_id
        metrics_bucket = os.getenv("METRICS_BUCKET", "metrics")
        artifacts_bucket = os.getenv("ARTIFACTS_BUCKET", "artifacts")
        model_bucket = os.getenv("MODEL_BUCKET", "models")

        # -------- progress wiring (same idea as ClassifierRunner) ------------
        eval_obj = getattr(cfg, "eval", None)
        eval_params = getattr(eval_obj, "params", {}) or {}
        _signals = eval_params.get("signals", None)
        _total_samples = int(eval_params.get("total_samples", 0) or 0)
        _batch_size_cfg = int(getattr(eval_obj, "batch_size", 1) or 1)
        if _total_samples <= 0:
            _total_samples = 1
        if _batch_size_cfg <= 0:
            _batch_size_cfg = 1
        _processed_samples = {"n": 0}



        # support resume_run_id from UI overrides
        resume_run_id = None
        raw_rid = eval_params.get("resume_run_id")
        if isinstance(raw_rid, (int, str)) and str(raw_rid).strip():
            try:
                resume_run_id = int(str(raw_rid))
            except Exception:
                resume_run_id = None
        # ---------------------------------------------------------------------

        # ----------------------- pre-run: model pull + register ----------------
        try:
            model_name = getattr(cfg.model, "name", None)
            model_ver = getattr(cfg.model, "version", None)
            local_w = getattr(cfg.model, "weights", None) or getattr(cfg.model, "path", None)
            if model_name and model_ver and local_w:
                key = f"models/{model_name}/{model_ver}/model.onnx"
                download_file(model_bucket, key, Path(str(local_w)), skip_if_exists=True)
            if local_w:
                lw = Path(str(local_w)).expanduser().resolve()
                name_hint = getattr(cfg, "benchmark_name", None) or _resolve_benchmark(cfg)
                ensure_model_registered_once(lw, name_hint=name_hint)
        except Exception as e:
            print(f"[WARN] pre-run model ops skipped: {e}")

        # --------------------------- eval-only path ---------------------------
        # eval_params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
        # requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or [])
        requested = list(getattr(eval_obj, "metrics", []) or [])
        strict = bool(eval_params.get("metrics_strict", True))
        preds_cfg = eval_params.get("predictions_json")

        img_ids = _image_ids(dataset)

        # values to fill depending on branch (eval-only vs incremental)
        preds_path: str
        run_dir: Path
        rid_for_artifacts: str
        processed_count: int = 0
        total_count: int = 0

        # --------------------------- eval-only path ---------------------------
        if preds_cfg:
            preds_path = str(preds_cfg)
            run_dir = out_dir
            total_images = len(img_ids) if img_ids else 0

            # normalize to COCO if user passed per-sample structure
            try:
                raw_preds = json.loads(Path(preds_path).read_text(encoding="utf-8"))
                if (
                    isinstance(raw_preds, list)
                    and raw_preds
                    and isinstance(raw_preds[0], dict)
                    and "detections" in raw_preds[0]
                ):
                    coco_preds = _flatten_to_coco(raw_preds)
                    tmp_coco = run_dir / "predictions.coco.json"
                    tmp_coco.write_text(json.dumps(coco_preds, ensure_ascii=False), encoding="utf-8")
                    preds_path = str(tmp_coco)
            except Exception:
                pass

            rid_for_artifacts = rid_fallback
            processed_count = total_images
            total_count = total_images

        # --------------------------- inference + incremental path -------------
        else:
            model = _load_detector_with_onnx(cfg)
            if not hasattr(model, "predict_batch"):
                raise TypeError("Detector model must implement predict_batch(paths).")

            # Optional class-id mapping (dataset<->model)
            _, model_to_dataset = _normalize_class_map(cfg)

            batch_size = _batch_size_cfg

            def infer_batch(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
                """
                Must return exactly one record per input sample.
                For detection we return {"id","path","detections": [...]}, where detections is a list of
                [x1,y1,x2,y2,score,cat] in absolute pixel coords (model space).
                """
                paths = [str(s["path"]) for s in samples]
                det_batches = model.predict_batch(paths)

                results: List[Dict[str, Any]] = []
                for dets, meta in zip(det_batches, samples):
                    img_id = int(meta.get("id", -1))
                    mapped: List[List[float]] = []
                    for (x1, y1, x2, y2, score, cls_id) in dets:
                        cls_id = int(cls_id)
                        ds_cat = int(model_to_dataset.get(cls_id, cls_id))
                        mapped.append([float(x1), float(y1), float(x2), float(y2), float(score), float(ds_cat)])
                    results.append(
                        {
                            "id": img_id,
                            "path": str(meta["path"]),
                            "detections": mapped,
                        }
                    )

                # --- Emit smooth progress AFTER finishing the heavy batch ---
                try:
                    _processed_samples["n"] += len(samples)
                    if _signals is not None and hasattr(_signals, "progress"):
                        pct = int((_processed_samples["n"] * 100) / max(1, _total_samples))
                        _signals.progress.emit(min(pct, 99))  # keep 100 for worker finalize
                except Exception:
                    pass
                # -------------------------------------------------------------

                return results

            # Incremental engine: start / resume according to resume_run_id
            result = run_incremental(
                cfg,
                _DatasetView(dataset, batch_size),
                infer_batch=infer_batch,
                sample_id_key="path",       # unique id key for resume/hashing
                resolve_sample_from_id=None,
                cancel=cancel_token,
                run_id=resume_run_id,       # None => start; int => resume
            )

            preds_path = str(result.get("predictions_json"))
            run_dir = Path(str(result.get("run_dir") or out_dir))

            # Normalize to COCO-flat file for metrics (predictions.coco.json)
            try:
                raw_preds = json.loads(Path(preds_path).read_text(encoding="utf-8"))
                if (
                    isinstance(raw_preds, list)
                    and raw_preds
                    and isinstance(raw_preds[0], dict)
                    and "detections" in raw_preds[0]
                ):
                    coco_preds = _flatten_to_coco(raw_preds)
                    tmp_coco = run_dir / "predictions.coco.json"
                    tmp_coco.write_text(json.dumps(coco_preds, ensure_ascii=False), encoding="utf-8")
                    preds_path = str(tmp_coco)
            except Exception:
                pass

            inc_run_id = result.get("run_id")
            rid_for_artifacts = str(inc_run_id if inc_run_id is not None else rid_fallback)
            processed_count = int(result.get("processed", 0) or 0)
            total_count = int(result.get("total", 0) or 0)

        # ------------------------------ metrics ------------------------------
        metrics = compute_metrics_from_config(
            dataset,
            preds_path,
            img_ids,
            requested=requested,
            strict=strict,
        )


        dt_total = time.time() - t0_total
        try:
            metrics["duration"] = round(dt_total, 3)
        except Exception:
            pass

        # Save + upload metrics artifacts
        (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        save_summary(
            run_dir,
            metrics,
            {"task": "detection", "domain": getattr(cfg, "domain", "unknown"), "benchmark": getattr(cfg, "benchmark_name", "")},
        )
        try:
            upload_file(metrics_bucket, f"metrics/{rid_for_artifacts}/metrics.json", run_dir / "metrics.json")
            upload_file(metrics_bucket, f"metrics/{rid_for_artifacts}/report.csv", run_dir / "report.csv")
        except Exception as e:
            print(f"[WARN] metrics/report upload failed: {e}")

        # Core artifacts (handy for UI links)
        try:
            prefix = f"artifacts/{rid_for_artifacts}/"
            for fname in (
                "predictions.json",
                "predictions.coco.json",
                "progress.json",
                "run_config.json",
                "config.used.json",
            ):
                fpath = run_dir / fname
                if fpath.exists():
                    upload_file(artifacts_bucket, prefix + fname, fpath)
        except Exception as e:
            print(f"[WARN] core artifacts upload failed: {e}")

        # Full run snapshot
        try:
            ctx = {
                "task": _task_name(cfg),
                "domain": _resolve_domain(cfg),
                "benchmark": _resolve_benchmark(cfg),
                "timestamp": run_dir.name,
            }
            upload_run_artifacts(run_dir, ctx)
        except Exception as e:
            print(f"[WARN] artifacts upload skipped: {e}")

        # return payload in the same shape as ClassifierRunner (for UI resume)
        return ensure_runner_result(
            {
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(preds_path),
                    "runtime_sec": f"{dt_total:.3f}",
                    "run_dir": str(run_dir),
                    "run_id": str(rid_for_artifacts),
                    "processed": str(processed_count),
                    "total": str(total_count),
                },
            }
        )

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

