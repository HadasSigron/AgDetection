# agvision/core/runners/segmenter_runner.py
from __future__ import annotations

import json
import importlib.util
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
from PIL import Image

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.eval.reporter import make_run_dir, save_summary
from agvision.core.metrics.segmentation import compute_metrics_from_config  # same API style as classifier

MaskLike = Union[str, Path, np.ndarray, Image.Image]


# ------------------------------- helpers --------------------------------------

def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """Adapter-agnostic iterator over dataset samples."""
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    if hasattr(dataset, "iter_images"):
        return dataset.iter_images()
    return iter(dataset)


def _out_dir(cfg: AppConfig) -> Path:
    """Resolve output directory (respect out_dir, otherwise under runs_root)."""
    params = getattr(cfg.eval, "params", {}) if hasattr(cfg, "eval") else {}
    user_out = params.get("out_dir")
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p
    rel = Path(make_run_dir("Segmentation", cfg.domain.value, cfg.benchmark_name))
    return rel if rel.is_absolute() else (cfg.paths.runs_root / rel)


def _dynamic_import(script_path: Path) -> Any:
    """Import a Python module from a file path (no package install required)."""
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
    """Build segmenter from a user script (models/<name>.py or explicit script_path)."""
    extra = dict(cfg.model.extra or {})
    entry = str(extra.get("entrypoint", "build"))
    script_path = Path(str(extra.get("script_path") or (Path("models") / f"{cfg.model.name}.py")))
    module = _dynamic_import(script_path)
    if not hasattr(module, entry):
        raise AttributeError(f"Entrypoint '{entry}' not found in {script_path}")
    return getattr(module, entry)(cfg)


def _load_segmenter(cfg: AppConfig) -> Any:
    """Build/Load segmenter according to cfg.model.format."""
    fmt = cfg.model.format
    if fmt == ModelFormat.script:
        return _build_segmenter_from_script(cfg)
    raise NotImplementedError(f"Model format '{fmt.value}' is not wired yet in SegmenterRunner.")


def _to_uint8_mask(arr: np.ndarray) -> np.ndarray:
    """Convert numeric masks to uint8 [0..255] for safe PNG writing."""
    if arr.dtype == np.bool_:
        return (arr.astype(np.uint8) * 255)
    uniq = np.unique(arr)
    if uniq.size <= 2 and set(uniq.tolist()).issubset({0, 1}):
        return (arr.astype(np.uint8) * 255)
    return np.clip(arr.astype(np.int32), 0, 255).astype(np.uint8)


def _save_mask(mask: MaskLike, dst_dir: Path, stem: str) -> Path:
    """
    Persist (or reference) a predicted mask on disk and return its path.

    Accepts:
      - str/Path: existing mask path (returned as-is)
      - np.ndarray 2D/(H,W,1): saved as PNG
      - PIL.Image.Image:      saved as PNG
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


# --------------------------------- runner --------------------------------------

class SegmenterRunner(BaseRunner):
    """
    Segmentation runner with two modes:
      (A) Eval-only: use precomputed predictions.json
      (B) Inference: build model, predict masks, write predictions.json

    Output contract (aligned with detection/classifier):
      - predictions.json  (list of {"id","path","mask"})
      - summary.json      (via save_summary)
      - return RunnerResult with {"metrics", "artifacts": {"predictions_json","run_dir"}}
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        out_dir = _out_dir(cfg)
        preds_path = out_dir / "predictions.json"
        masks_dir = out_dir / "masks"

        # unified, fail-soft config extraction
        params = getattr(cfg.eval, "params", {}) or {}
        requested = list(getattr(cfg.eval, "metrics", []) or [])
        if not requested:
            raise ValueError("cfg.eval.metrics must be a non-empty list (e.g., ['miou','dice']).")

        # --------- (A) Eval-only ----------
        pred_json_path = params.get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))

            # Build id -> GT path map from dataset
            id_to_gt: Dict[int, Optional[Path]] = {}
            for s in _iter_samples(dataset):
                sid = int(s.get("id", 0))
                gt = s.get("mask_path") or s.get("gt_mask_path")
                id_to_gt[sid] = Path(str(gt)) if gt else None

            # Align pairs where GT exists
            y_true_paths: List[Path] = []
            y_pred_paths: List[Path] = []
            for p in preds:
                sid = int(p.get("id", 0))
                gt = id_to_gt.get(sid)
                pr = Path(str(p.get("mask"))) if p.get("mask") else None
                if gt is not None and pr is not None:
                    y_true_paths.append(gt)
                    y_pred_paths.append(pr)

            metrics = compute_metrics_from_config(y_true_paths, y_pred_paths, requested=requested, **params)

            # persist summary like detection/classifier
            save_summary(out_dir, metrics, {
                "task": cfg.task.value,
                "domain": cfg.domain.value,
                "benchmark": cfg.benchmark_name,
            })

            return ensure_runner_result({
                "metrics": metrics,
                "artifacts": {"predictions_json": str(pred_json_path), "run_dir": str(out_dir)},
            })

        # --------- (B) Inference ----------
        model = _load_segmenter(cfg)
        if not hasattr(model, "predict_batch"):
            raise TypeError("Segmenter model must implement predict_batch(paths) -> List[MaskLike].")

        bs = int(getattr(cfg.eval, "batch_size", 1) or 1)

        preds_out: List[Dict[str, Any]] = []
        y_true_paths: List[Path] = []
        y_pred_paths: List[Path] = []

        batch: List[Dict[str, Any]] = []
        for sample in _iter_samples(dataset):
            if _is_cancelled(cancel_token):
                break
            batch.append(sample)
            if len(batch) >= bs:
                self._flush_batch(model, batch, masks_dir, preds_out, y_true_paths, y_pred_paths)
                batch.clear()

        if batch and not _is_cancelled(cancel_token):
            self._flush_batch(model, batch, masks_dir, preds_out, y_true_paths, y_pred_paths)

        preds_path.write_text(json.dumps(preds_out, ensure_ascii=False), encoding="utf-8")

        metrics = compute_metrics_from_config(y_true_paths, y_pred_paths, requested=requested, **params)

        # persist summary for symmetry with other runners
        save_summary(out_dir, metrics, {
            "task": cfg.task.value,
            "domain": cfg.domain.value,
            "benchmark": cfg.benchmark_name,
        })

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {"predictions_json": str(preds_path), "run_dir": str(out_dir)},
        })

    # ---------------------------- internal ---------------------------------

    @staticmethod
    def _flush_batch(
        model: Any,
        batch: List[Dict[str, Any]],
        masks_dir: Path,
        out_json: List[Dict[str, Any]],
        y_true_paths: List[Path],
        y_pred_paths: List[Path],
    ) -> None:
        """
        Run a batch and collect results.

        Contract:
          predict_batch(paths: List[str]) -> List[MaskLike]
        """
        paths = [str(s["path"]) for s in batch]
        masks = list(model.predict_batch(paths))  # type: ignore[assignment]

        if len(masks) != len(batch):
            raise RuntimeError("predict_batch must return one mask per input.")

        # normalize to file paths and collect pairs with GT when available
        for s, m in zip(batch, masks):
            sid = int(s.get("id", 0))
            pred_path = _save_mask(m, masks_dir, f"{sid:08d}")

            gt = s.get("mask_path") or s.get("gt_mask_path")
            if gt:
                y_true_paths.append(Path(str(gt)))
                y_pred_paths.append(pred_path)

            out_json.append({
                "id": sid,
                "path": str(s["path"]),
                "mask": str(pred_path),
            })
