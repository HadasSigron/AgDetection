# agvision/core/runners/detector_runner.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult
from agvision.core.eval.reporter import make_run_dir, save_predictions, save_summary
from agvision.core.metrics.detection import evaluate_coco

# Optional loader (existing OOP registry). If available, we use it as fallback.
try:
    from agvision.core.models.registry import load_detector as _registry_load_detector  # noqa: F401
except Exception:
    _registry_load_detector = None  # type: ignore[misc]


def _is_cancelled(token: Any | None) -> bool:
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_images(dataset: Any) -> Iterable[Dict[str, Any]]:
    if hasattr(dataset, "iter_images"):
        return dataset.iter_images()
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()  # some adapters may reuse the same shape
    return iter(dataset)


def _image_ids(dataset: Any) -> List[int]:
    if hasattr(dataset, "image_ids"):
        xs = dataset.image_ids()
        return list(xs) if not isinstance(xs, list) else xs
    if hasattr(dataset, "coco_gt"):
        try:
            return list(dataset.coco_gt().getImgIds())
        except Exception:
            return []
    # Fallback: collect from stream
    try:
        return [int(s["id"]) for s in _iter_images(dataset)]
    except Exception:
        return []


def _out_dir(cfg: AppConfig) -> Path:
    user_out = cfg.eval.params.get("out_dir") if hasattr(cfg.eval, "params") else None
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p
    rel = Path(make_run_dir("Detection", cfg.domain.value, cfg.benchmark_name))
    return rel if rel.is_absolute() else (cfg.paths.runs_root / rel)


def _dynamic_detector_from_script(cfg: AppConfig):
    """
    Load a detection model via script plugin (models/<name>.py).

    Contract for detector plugin object:
      predict_batch(batch: List[Dict]) -> List[List[Tuple[x1,y1,x2,y2,score,cls]]]
      Each batch item corresponds to an input image/sample.
    """
    from importlib.util import spec_from_file_location, module_from_spec
    extra = dict(cfg.model.extra or {})
    if "script_path" in extra and extra["script_path"]:
        script_path = Path(str(extra["script_path"]))
    else:
        script_path = Path("models") / f"{cfg.model.name}.py"

    spec = spec_from_file_location(script_path.stem, script_path.resolve())
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import detector script: {script_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[arg-type]
    entry = getattr(module, str(extra.get("entrypoint", "build")))
    return entry(cfg)


def _build_detector(cfg: AppConfig):
    fmt = cfg.model.format
    if fmt == ModelFormat.script:
        return _dynamic_detector_from_script(cfg)
    if _registry_load_detector is not None:
        # Use your teammate's OOP registry if present (YOLO/…)
        return _registry_load_detector({
            "model_path": (cfg.model.weights or "").as_posix(),
            "device": cfg.eval.device,
            "imgsz": int(cfg.model.imgsz or 640),
            "conf_threshold": float(cfg.eval.params.get("conf_threshold", 0.25)),
            "iou_threshold": float(cfg.eval.params.get("iou_threshold", 0.45)),
        })
    raise NotImplementedError(f"No detector loader for format={fmt.value!r}.")


class DetectorRunner(BaseRunner):
    """
    AppConfig-native detector runner.
    Supports:
      - Eval-only (cfg.eval.params['predictions_json'])
      - Inference via script plugin OR existing model registry
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        run_dir = _out_dir(cfg)
        img_ids = _image_ids(dataset)

        # --- predictions source ---
        preds_path: str
        if cfg.eval.params.get("predictions_json"):
            preds_path = str(cfg.eval.params["predictions_json"])
        else:
            model = _build_detector(cfg)
            bs = int(cfg.eval.batch_size or 1)
            preds_coco: List[Dict[str, Any]] = []

            batch: List[Dict[str, Any]] = []
            metas: List[Dict[str, Any]] = []
            for sample in _iter_images(dataset):
                if _is_cancelled(cancel_token):
                    break
                sid = int(sample["id"])
                batch.append(sample)
                metas.append({"id": sid})
                if len(batch) >= bs:
                    for dets, meta in zip(model.predict_batch(batch), metas):
                        for (x1, y1, x2, y2, score, cls_id) in dets:
                            preds_coco.append({
                                "image_id": int(meta["id"]),
                                "category_id": int(cls_id),
                                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                                "score": float(score),
                            })
                    batch, metas = [], []
            if batch and not _is_cancelled(cancel_token):
                for dets, meta in zip(model.predict_batch(batch), metas):
                    for (x1, y1, x2, y2, score, cls_id) in dets:
                        preds_coco.append({
                            "image_id": int(meta["id"]),
                            "category_id": int(cls_id),
                            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            "score": float(score),
                        })
            preds_path = save_predictions(run_dir, preds_coco)

        # --- evaluate + persist ---
        metrics = evaluate_coco(dataset.coco_gt(), preds_path, img_ids)
        save_summary(run_dir, metrics, {
            "task": cfg.task.value,
            "domain": cfg.domain.value,
            "benchmark": cfg.benchmark_name,
        })

        return {
            "metrics": metrics,
            "artifacts": {"predictions_json": preds_path, "run_dir": str(run_dir)},
        }
