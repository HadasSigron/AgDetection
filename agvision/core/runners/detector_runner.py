# core/runners/detector_runner.py
from __future__ import annotations

import json
import os
import importlib.util
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from core.runners.base import BaseRunner
from core.config.schema import AppConfig, ModelFormat
from core.types.runner_result import RunnerResult, ensure_runner_result
from core.metrics.detection import compute_metrics_from_config
from core.eval.reporter import save_summary

# Object Storage (MinIO/S3)
from core.io.minio_integration import ensure_model_registered_once, upload_run_artifacts
from core.io.storage_service import upload_file, download_file

# Incremental/resume helpers for detection streaming
from core.eval.incremental import (
    PredictionsWriter,
    ResumeContext,
    discover_done_ids,
    mark_done_local,
    mark_done_s3,
    compute_config_signature,
    should_disable_resume,
    write_config_signature,
)

# Optional registry loader
try:
    from core.models.registry import load_detector as _registry_load_detector  # noqa: F401
except Exception:  # pragma: no cover
    _registry_load_detector = None  # type: ignore[misc]

# Optional ONNX conversion manager
try:
    from core.convert.manager import ModelConverter  # type: ignore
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


def _is_cancelled(token: Any | None) -> bool:
    """Cooperative cancel check (supports objects exposing .is_set())."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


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
            # Non-fatal; fall back to original weights
            pass

    return _registry_load_detector(
        {
            "model_path": weights.as_posix(),
            "device": device,
            "imgsz": imgsz,
            "conf_threshold": conf_thr,
            "iou_threshold": iou_thr,
        }
    )


# --------------------------------- runner --------------------------------------

class DetectorRunner(BaseRunner):
    """
    AppConfig-native detection runner with:
      - ONNX-first loading (graceful fallback)
      - Incremental, streaming COCO predictions (atomic writer)
      - Cloud-aware resume markers (local + MinIO)
      - MinIO uploads: metrics/report, core artifacts, full snapshot
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        out_dir = _out_dir(cfg)
        rid = _resolve_run_id(out_dir)
        metrics_bucket = os.getenv("METRICS_BUCKET", "metrics")
        artifacts_bucket = os.getenv("ARTIFACTS_BUCKET", "artifacts")
        model_bucket = os.getenv("MODEL_BUCKET", "models")
        _batch_counter = {"i": 0}


        # --- Progress wiring (injected by EvalWorker) ---
        _eval_params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
        _signals = _eval_params.get("signals", None)
        _total_samples = int(_eval_params.get("total_samples", 0) or 0)
        _bs_cfg = int(getattr(getattr(cfg, "eval", None), "batch_size", 1) or 1)
        if _total_samples <= 0:
            _total_samples = 1
        if _bs_cfg <= 0:
            _bs_cfg = 1
        _total_batches = int((_total_samples + _bs_cfg - 1) // _bs_cfg)
        _state = {"done_batches": 0, "last_pct": -1}

        def _emit_after_batch() -> None:
            """Emit progress after a real inference batch has been processed."""
            try:
                _state["done_batches"] += 1
                pct = int((_state["done_batches"] * 100) / max(1, _total_batches))
                # keep final 100% for the worker finalize
                pct = min(pct, 99)
                if _signals is not None and hasattr(_signals, "progress") and pct != _state["last_pct"]:
                    _state["last_pct"] = pct
                    _signals.progress.emit(pct)
            except Exception:
                pass
        # -----------------------------------------------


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
        eval_params = getattr(getattr(cfg, "eval", None), "params", {}) or {}
        requested = list(getattr(getattr(cfg, "eval", None), "metrics", []) or [])
        strict = bool(eval_params.get("metrics_strict", True))
        preds_cfg = eval_params.get("predictions_json")

        img_ids = _image_ids(dataset)

        if preds_cfg:
            preds_path = str(preds_cfg)
        else:
            # --------------------------- inference path -----------------------
            # Resume control via config signature guard (same pattern as your detection draft)
            resume_enabled = os.getenv("RESUME_ENABLED", "true").lower() == "true"
            cfg_sig = compute_config_signature(cfg)
            if resume_enabled and should_disable_resume(out_dir, cfg_sig):
                resume_enabled = False
            write_config_signature(out_dir, cfg_sig)

            # Load detector (ONNX-first)
            model = _load_detector_with_onnx(cfg)
            if not hasattr(model, "predict_batch"):
                raise TypeError("Detector model must implement predict_batch(paths).")

            # Optional class-id mapping (dataset<->model)
            _, model_to_dataset = _normalize_class_map(cfg)

            # Discover done ids (local + S3) for resume by image_id/id
            done_ids: set[str] = set()
            if resume_enabled:
                ctx = ResumeContext(
                    run_dir=out_dir,
                    s3_bucket=artifacts_bucket,
                    s3_prefix=f"artifacts/{rid}/",
                    id_keys=["image_id", "id"],
                )
                done_ids = discover_done_ids(ctx)

            # Streaming, atomic predictions file (COCO list of records)
            preds_path_p = Path(out_dir) / "predictions.json"
            writer = PredictionsWriter(preds_path_p)

            bs = int(getattr(getattr(cfg, "eval", None), "batch_size", 1) or 1)
            batch: List[Dict[str, Any]] = []
            metas: List[Dict[str, Any]] = []

            def _append(records: List[Dict[str, Any]]) -> None:
                """Append COCO records atomically."""
                writer.append_many(records)

            for sample in _iter_samples(dataset):
                if _is_cancelled(cancel_token):
                    break

                sid = int(sample.get("id", -1))
                if resume_enabled and str(sid) in done_ids:
                    continue

                metas.append({"id": sid})
                batch.append(sample)

                if len(batch) >= bs:
                    # Inference
                    paths = [str(s["path"]) for s in batch]
                    det_batches = model.predict_batch(paths)
                    _emit_after_batch()

                    # Build COCO records
                    out_records: List[Dict[str, Any]] = []
                    for dets, meta in zip(det_batches, metas):
                        img_id = int(meta["id"])
                        for (x1, y1, x2, y2, score, cls_id) in dets:
                            cls_id = int(cls_id)
                            ds_cat = int(model_to_dataset.get(cls_id, cls_id))
                            out_records.append(
                                {
                                    "image_id": img_id,
                                    "category_id": ds_cat,
                                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                    "score": float(score),
                                }
                            )

                    if out_records:
                        _append(out_records)

                    # Upload tiny overlay placeholders (progress visibility like classifier)
                    _batch_counter["i"] += 1
                    batch_idx = _batch_counter["i"]
                    try:
                        import tempfile
                        for m in metas:
                            img_id = int(m["id"])
                            key = f"artifacts/{rid}/{batch_idx}/overlay_{img_id}.png"
                            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                                tmp_path = Path(tmp.name)
                            tmp_path.write_bytes(b"")  # zero-byte placeholder
                            upload_file(artifacts_bucket, key, tmp_path)
                            try:
                                tmp_path.unlink(missing_ok=True)
                            except Exception:
                                pass
                    except Exception as e:
                        print(f"[WARN] overlay upload failed for batch {batch_idx}: {e}")

                    # Mark resume progress (local + S3)
                    for m in metas:
                        sid_str = str(int(m["id"]))
                        try:
                            mark_done_local(out_dir, sid_str)
                            mark_done_s3(artifacts_bucket, f"artifacts/{rid}/", sid_str)
                        except Exception as e:
                            print(f"[WARN] failed to mark sample {sid_str} as done: {e}")

                    batch.clear()
                    metas.clear()

            # Flush tail
            if batch and not _is_cancelled(cancel_token):
                paths = [str(s["path"]) for s in batch]
                det_batches = model.predict_batch(paths)
                _emit_after_batch()

                out_records: List[Dict[str, Any]] = []
                for dets, meta in zip(det_batches, metas):
                    img_id = int(meta["id"])
                    for (x1, y1, x2, y2, score, cls_id) in dets:
                        cls_id = int(cls_id)
                        ds_cat = int(model_to_dataset.get(cls_id, cls_id))
                        out_records.append(
                            {
                                "image_id": img_id,
                                "category_id": ds_cat,
                                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                "score": float(score),
                            }
                        )
                if out_records:
                    _append(out_records)

                try:
                    _batch_counter["i"] += 1
                    batch_idx = _batch_counter["i"]
                    import tempfile
                    for m in metas:
                        img_id = int(m["id"])
                        key = f"artifacts/{rid}/{batch_idx}/overlay_{img_id}.png"
                        with tempfile.NamedTemporaryFile(delete=False) as tmp:
                            tmp_path = Path(tmp.name)
                        tmp_path.write_bytes(b"")
                        upload_file(artifacts_bucket, key, tmp_path)
                        try:
                            tmp_path.unlink(missing_ok=True)
                        except Exception:
                            pass
                except Exception as e:
                    print(f"[WARN] overlay upload failed for batch {batch_idx}: {e}")

                for m in metas:
                    sid_str = str(int(m["id"]))
                    try:
                        mark_done_local(out_dir, sid_str)
                        mark_done_s3(artifacts_bucket, f"artifacts/{rid}/", sid_str)
                    except Exception as e:
                        print(f"[WARN] failed to mark sample {sid_str} as done: {e}")

            preds_path = str(preds_path_p)

        # ------------------------------ metrics ------------------------------
        metrics = compute_metrics_from_config(
            dataset,
            preds_path,
            _image_ids(dataset),
            requested=requested,
            strict=strict,
        )

        # Save + upload metrics artifacts (same as classifier)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")
        save_summary(
            out_dir,
            metrics,
            {"task": "detection", "domain": getattr(cfg, "domain", "unknown"), "benchmark": getattr(cfg, "benchmark_name", "")},
        )
        try:
            upload_file(metrics_bucket, f"metrics/{rid}/metrics.json", out_dir / "metrics.json")
            upload_file(metrics_bucket, f"metrics/{rid}/report.csv", out_dir / "report.csv")
        except Exception as e:
            print(f"[WARN] metrics/report upload failed: {e}")

        # ------------------ Minimal explicit artifact uploads ------------------
        try:
            prefix = f"artifacts/{rid}/"
            for fname in ("predictions.json", "progress.json", "run_config.json", "config.used.json"):
                fpath = out_dir / fname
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
                "timestamp": out_dir.name,
            }
            upload_run_artifacts(out_dir, ctx)
        except Exception as e:
            print(f"[WARN] artifacts upload skipped: {e}")

        return ensure_runner_result(
            {
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(preds_path),
                    "run_dir": str(out_dir),
                    "run_id": rid,
                },
            }
        )
