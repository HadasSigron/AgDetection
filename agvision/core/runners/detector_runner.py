# agvision/core/runners/detector_runner.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple  # <-- added Tuple

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.eval.store import make_run_dir
from agvision.core.eval.reporter import save_predictions, save_summary
from agvision.core.metrics.detection import compute_metrics_from_config

try:
    from agvision.core.models.registry import load_detector as _registry_load_detector  # noqa: F401
except Exception:
    _registry_load_detector = None  # type: ignore[misc]

import json
try:
    import yaml  # optional; used only if class_map file is YAML
except Exception:  # pragma: no cover
    yaml = None


# ------------------------------- helpers --------------------------------------

def _is_cancelled(token: Any | None) -> bool:
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)

def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    if hasattr(dataset, "iter_images"):
        return dataset.iter_images()
    return iter(dataset)

def _image_ids(dataset: Any) -> List[int]:
    if hasattr(dataset, "image_ids"):
        xs = dataset.image_ids()
        return xs if isinstance(xs, list) else list(xs)
    if hasattr(dataset, "coco_gt"):
        try:
            return list(dataset.coco_gt().getImgIds())
        except Exception:
            return []
    try:
        return [int(s["id"]) for s in _iter_samples(dataset)]
    except Exception:
        return []

def _out_dir(cfg: AppConfig) -> Path:
    return make_run_dir(cfg)

def _dynamic_detector_from_script(cfg: AppConfig):
    from importlib.util import spec_from_file_location, module_from_spec
    extra = dict(cfg.model.extra or {})
    script_path = Path(str(extra.get("script_path") or (Path("models") / f"{cfg.model.name}.py")))
    spec = spec_from_file_location(script_path.stem, script_path.resolve())
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import detector script: {script_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[arg-type]
    entry = getattr(module, str(extra.get("entrypoint", "build")))
    return entry(cfg)

def _build_detector(cfg: AppConfig):
    """Build/Load a detector according to cfg.model.format and optional registry."""
    if cfg.model.format == ModelFormat.script:
        return _dynamic_detector_from_script(cfg)
    if _registry_load_detector is not None:
        params = getattr(cfg.eval, "params", {}) or {}
        w = getattr(cfg.model, "weights", None)

        # Accept both keys: iou_threshold (canonical) and nms_iou (alias)
        iou_thr = float(params.get("iou_threshold", params.get("nms_iou", 0.45)))
        conf_thr = float(params.get("conf_threshold", 0.25))

        return _registry_load_detector({
            "model_path": (w.as_posix() if w else ""),
            "device": cfg.eval.device,
            "imgsz": int(getattr(cfg.model, "imgsz", 640) or 640),
            "conf_threshold": conf_thr,
            "iou_threshold": iou_thr,
        })
    raise NotImplementedError(f"No detector loader for format={cfg.model.format.value!r}.")


# ---------- class-map normalization (robust) ----------

def _read_mapping_file(path: Path) -> Dict[int, int]:
    """
    Read a mapping file that can be JSON or YAML.
    Expected content: { <dataset_category_id>: <model_class_index>, ... }
    Keys/values will be cast to int.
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
        # Interpret as positional list: index -> model class index
        return {int(i): int(v) for i, v in enumerate(data)}
    if isinstance(data, dict):
        return {int(k): int(v) for k, v in data.items()}
    raise ValueError(f"Unsupported mapping content in {path}: {type(data)!r}")

def _parse_inline_mapping_string(raw: str) -> Dict[int, int] | None:
    """
    Try to parse an inline JSON/YAML mapping given as a string, e.g. "{0: 47}" or "[47]".
    Returns a dict if parsing succeeds, else None.
    """
    s = raw.strip()
    if not s or s[0] not in "{[":
        return None
    try:
        # First try JSON (requires quotes on keys). If it fails, try YAML (more lenient).
        return {int(k): int(v) for k, v in json.loads(s).items()}  # type: ignore[union-attr]
    except Exception:
        if yaml is None:
            return None
        obj = yaml.safe_load(s)
        if isinstance(obj, dict):
            return {int(k): int(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return {int(i): int(v) for i, v in enumerate(obj)}
        return None

def _normalize_class_map(cfg) -> Dict[int, int]:
    """
    Normalize cfg.dataset.class_map to a dict[int,int].
    Accepts:
      - dict (inline in YAML)
      - list (positional mapping)
      - string/Path that is an *inline* JSON/YAML map (e.g. "{0: 47}" or "[47]")
      - string/Path that points to a JSON/YAML file on disk
      - None / empty → identity mapping (return {})
    Relative file paths are resolved against cfg.dataset.root.
    """
    raw = getattr(cfg.dataset, "class_map", None)
    if raw in (None, {}, []):
        return {}

    # If it's already a dict/list — normalize ints and return
    try:
        if isinstance(raw, dict):
            return {int(k): int(v) for k, v in raw.items()}
        if isinstance(raw, list):
            return {int(i): int(v) for i, v in enumerate(raw)}
    except (ValueError, TypeError) as e:
        raise ValueError(f"All values must be convertible to integers: {e}")

    # Convert Path/str to a string form and detect inline vs file
    s = str(raw).strip()

    # Try to parse inline JSON/YAML mapping: starts with "{" or "["
    def try_parse(content: str, path: str | None = None) -> Dict[int, int]:
        """Helper to parse either inline or file content as JSON/YAML."""
        try:
            try:
                obj = json.loads(content)
            except json.JSONDecodeError:
                if yaml is None:
                    raise ValueError("YAML support not available and content is not valid JSON")
                obj = yaml.safe_load(content)

            if obj is None:  # Handle edge case where yaml.safe_load returns None
                raise ValueError("Empty or invalid class map")

            if isinstance(obj, dict):
                try:
                    return {int(k): int(v) for k, v in obj.items()}
                except (ValueError, TypeError) as e:
                    err = f"All keys and values{' in ' + str(path) if path else ''} must be convertible to integers"
                    raise ValueError(f"{err}: {e}")
            elif isinstance(obj, list):
                try:
                    return {int(i): int(v) for i, v in enumerate(obj)}
                except (ValueError, TypeError) as e:
                    err = f"All values{' in ' + str(path) if path else ''} must be convertible to integers"
                    raise ValueError(f"{err}: {e}")
            elif isinstance(obj, str):
                raise ValueError(f"Class map{' file ' + str(path) if path else ''} must be a dict or list, not a string")
            else:
                msg = f"Class map{' file ' + str(path) if path else ''} must contain a dict or list"
                raise ValueError(msg)
        except (json.JSONDecodeError, yaml.YAMLError) as e:
            context = f" in {path}" if path else ""
            raise ValueError(f"Failed to parse JSON/YAML{context}: {e}")

    # First check for inline JSON/YAML
    s = str(raw).strip()
    if s and s[0] in "{[\"'":  # Also treat quoted strings as inline JSON
        try:
            return try_parse(s)
        except ValueError as e:
            raise ValueError(f"Failed to parse inline class_map: {e}")

    # Treat as a path to a file
    try:
        p = Path(s)
        if not p.is_absolute():
            if not hasattr(cfg.dataset, "root"):
                raise ValueError("Relative class_map paths require cfg.dataset.root to be set")
            root = Path(str(cfg.dataset.root)).expanduser().resolve()
            p = (root / p).resolve()

        if not p.exists():
            raise FileNotFoundError(f"Class map file not found: {p}")

        with open(p, 'r') as f:
            content = f.read().strip()
            return try_parse(content, p)
    except FileNotFoundError:
        raise
    except (IOError, OSError) as e:
        raise FileNotFoundError(f"Error reading class map file {p}: {e}")
    except ValueError as e:
        raise ValueError(f"Error parsing class map file {p}: {e}")
    except Exception as e:
        raise ValueError(f"Unexpected error with class map file {p}: {e}")
def _make_class_maps(cfg) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Returns (dataset->model, model->dataset) maps.
    If no mapping provided, both are empty (identity implied).
    """
    d2m = _normalize_class_map(cfg)
    if not d2m:
        return {}, {}
    m2d: Dict[int, int] = {}
    for d_id, m_id in d2m.items():
        m2d[int(m_id)] = int(d_id)
    return d2m, m2d


def _flush_batch(model: Any,
                 batch: List[Dict[str, Any]],
                 metas: List[Dict[str, Any]],
                 out: List[Dict[str, Any]],
                 model_to_dataset_cls: Dict[int, int] | None = None) -> None:
    """
    Run a batch through the detector (batch-only API) and append COCO-format predictions.

    Model contract:
      predict_batch(batch) -> List[List[(x1, y1, x2, y2, score, cls_id)]]
        - returns a list of detections per input sample

    We MUST convert model class indices to COCO dataset category_ids using the
    inverse class map (model->dataset). If no map is provided, we assume identity.
    """
    m2d = model_to_dataset_cls or {}
    for dets, meta in zip(model.predict_batch(batch), metas):
        img_id = int(meta["id"])
        for (x1, y1, x2, y2, score, cls_id) in dets:
            cls_id = int(cls_id)
            ds_cat = int(m2d.get(cls_id, cls_id))  # map model idx -> dataset category_id
            out.append({
                "image_id": img_id,
                "category_id": ds_cat,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],  # COCO: [x,y,w,h]
                "score": float(score),
            })


# --------------------------------- runner --------------------------------------

class DetectorRunner(BaseRunner):
    """
    Detector runner aligned with classifier runner.

    Modes:
      (A) Eval-only:
          If cfg.eval.params['predictions_json'] is provided, skip inference and
          compute metrics strictly as requested by cfg.eval.metrics.

      (B) Inference:
          Otherwise build a detector and run batched inference (batch-only API).
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        run_dir = _out_dir(cfg)
        img_ids = _image_ids(dataset)

        params = getattr(cfg.eval, "params", {}) or {}
        requested = list(cfg.eval.metrics)
        strict = bool(params.get("metrics_strict", True))

        # Build class maps (dataset<->model)
        dataset_to_model, model_to_dataset = _make_class_maps(cfg)

        preds_cfg = params.get("predictions_json")
        if preds_cfg:
            preds_path = str(preds_cfg)
        else:
            model = _build_detector(cfg)

            if not hasattr(model, "predict_batch"):
                raise TypeError("Detector model must implement predict_batch(batch) -> list-of-detections per sample.")

            bs = int(getattr(cfg.eval, "batch_size", 1) or 1)
            preds_coco: List[Dict[str, Any]] = []
            batch: List[Dict[str, Any]] = []
            metas: List[Dict[str, Any]] = []

            for sample in _iter_samples(dataset):
                if _is_cancelled(cancel_token):
                    break
                metas.append({"id": int(sample["id"])})
                batch.append(sample)
                if len(batch) >= bs:
                    _flush_batch(model, batch, metas, preds_coco, model_to_dataset_cls=model_to_dataset)
                    batch.clear()
                    metas.clear()

            if batch and not _is_cancelled(cancel_token):
                _flush_batch(model, batch, metas, preds_coco, model_to_dataset_cls=model_to_dataset)

            preds_path = save_predictions(run_dir, preds_coco)

        metrics = compute_metrics_from_config(
            dataset, preds_path, img_ids, requested=requested, strict=strict
        )

        save_summary(run_dir, metrics, {
            "task": cfg.task.value,
            "domain": cfg.domain.value,
            "benchmark": cfg.benchmark_name,
        })

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {"predictions_json": preds_path, "run_dir": str(run_dir)},
        })
