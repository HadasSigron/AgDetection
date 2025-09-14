# agvision/core/runners/segmenter_runner.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import json
from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.eval.reporter import make_run_dir

# NOTE:
# Wire your actual segmentation metrics in core/metrics/segmentation.py
# (e.g., compute_mIoU, compute_dice). Here we keep a minimal skeleton.

def _out_dir(cfg: AppConfig) -> Path:
    user_out = cfg.eval.params.get("out_dir") if hasattr(cfg.eval, "params") else None
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p
    rel = Path(make_run_dir("Segmentation", cfg.domain.value, cfg.benchmark_name))
    return rel if rel.is_absolute() else (cfg.paths.runs_root / rel)


def _build_segmenter(cfg: AppConfig):
    fmt = cfg.model.format
    if fmt == ModelFormat.script:
        # Same dynamic plugin pattern as in classifier/detector
        from importlib.util import spec_from_file_location, module_from_spec
        extra = dict(cfg.model.extra or {})
        if "script_path" in extra and extra["script_path"]:
            script_path = Path(str(extra["script_path"]))
        else:
            script_path = Path("models") / f"{cfg.model.name}.py"
        spec = spec_from_file_location(script_path.stem, script_path.resolve())
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to import segmenter script: {script_path}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[arg-type]
        entry = getattr(module, str(extra.get("entrypoint", "build")))
        return entry(cfg)

    raise NotImplementedError(f"No segmenter loader for format={fmt.value!r}.")


class SegmenterRunner(BaseRunner):
    """
    AppConfig-native segmentation runner (skeleton).

    Contract for plugin model:
      predict_batch(batch) -> List[np.ndarray | PIL.Image | path], where each entry
      is a mask aligned with the corresponding input item.
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        run_dir = _out_dir(cfg)
        preds_path = run_dir / "predictions.json"

        if cfg.eval.params.get("predictions_json"):
            # Eval-only path: load masks/preds and compute metrics (not shown here).
            return ensure_runner_result({
                "metrics": {"miou": 0.0, "dice": 0.0},  # TODO: call your real metrics
                "artifacts": {"predictions_json": str(cfg.eval.params["predictions_json"]),
                              "run_dir": str(run_dir)},
            })

        model = _build_segmenter(cfg)
        bs = int(cfg.eval.batch_size or 1)
        all_preds: List[Dict[str, Any]] = []

        batch: List[Dict[str, Any]] = []
        for sample in (dataset.iter_images() if hasattr(dataset, "iter_images") else dataset.iter_samples()):
            if hasattr(cancel_token, "is_set") and cancel_token.is_set():
                break
            batch.append(sample)
            if len(batch) >= bs:
                # Your plugin should return a list of masks (or paths to saved masks).
                masks = model.predict_batch(batch)
                for s, mask in zip(batch, masks):
                    all_preds.append({"id": int(s.get("id", 0)), "mask": str(mask)})
                batch.clear()
        if batch and not (hasattr(cancel_token, "is_set") and cancel_token.is_set()):
            masks = model.predict_batch(batch)
            for s, mask in zip(batch, masks):
                all_preds.append({"id": int(s.get("id", 0)), "mask": str(mask)})

        preds_path.write_text(json.dumps(all_preds), encoding="utf-8")

        # TODO: Replace with real segmentation metrics (mIoU/Dice)
        metrics = {"miou": 0.0, "dice": 0.0}
        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {"predictions_json": str(preds_path), "run_dir": str(run_dir)},
        })
