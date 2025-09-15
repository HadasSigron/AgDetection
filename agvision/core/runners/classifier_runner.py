# agvision/core/runners/classifier_runner.py
from __future__ import annotations

import json
import time
import importlib.util
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.metrics.classification import compute_prf1_accuracy
from agvision.core.eval.reporter import make_run_dir  # runs/<task>/<domain>/<bench>/<ts>
from agvision.core.metrics.classification import compute_metrics_from_config

# Optional wrapper (loaded only if present)
try:
    from agvision.core.models.torchscript import TorchscriptClassifier  # noqa: F401
except Exception:
    TorchscriptClassifier = None  # type: ignore[misc]


# ------------------------------- helpers --------------------------------------

def _is_cancelled(token: Any | None) -> bool:
    """Best-effort cancellation check. Supports tokens with .is_set() or truthy flags."""
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """
    Normalized access over dataset adapters.

    Expected per-sample keys (classification):
      { "id": int, "path": str, "label": int }
    """
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    return iter(dataset)


def _out_dir(cfg: AppConfig) -> Path:
    """
    Resolve the output directory:
      1) Respect cfg.eval.params['out_dir'] if provided.
      2) Otherwise use the reporter convention under cfg.paths.runs_root.
    """
    params = getattr(cfg.eval, "params", {}) if hasattr(cfg, "eval") else {}
    user_out = params.get("out_dir")
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p

    rel = Path(make_run_dir("Classification", cfg.domain.value, cfg.benchmark_name))
    return rel if rel.is_absolute() else (cfg.paths.runs_root / rel)


def _dynamic_import(script_path: Path) -> Any:
    """
    Import a Python module from a filesystem path (no package install required).

    The module is expected to expose a callable entrypoint (default: 'build')
    that returns a classifier object implementing either:
      - predict_batch(paths: List[str]) -> tuple[List[int], Optional[List[List[float]]]]
      - predict(path: str) -> int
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


def _build_classifier_from_script(cfg: AppConfig) -> Any:
    """
    Build a classifier from a user script.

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
    return getattr(module, entry_name)(cfg)  # pass cfg so the plugin can read device/imgsz/num_classes/etc.


def _load_classifier(cfg: AppConfig) -> Any:
    """
    Build/Load a classifier according to cfg.model.format.

    Supported:
      - script:      dynamic plugin file
      - torchscript: TorchscriptClassifier wrapper (if available)

    Not yet wired here (raise NotImplementedError):
      - timm, onnx, tensorrt
    """
    fmt = cfg.model.format

    if fmt == ModelFormat.script:
        return _build_classifier_from_script(cfg)

    if fmt == ModelFormat.torchscript:
        if TorchscriptClassifier is None:
            raise RuntimeError("TorchscriptClassifier wrapper is not available in this build.")
        weights = (cfg.model.weights or "").as_posix()
        if not weights:
            raise ValueError("cfg.model.weights is required for format='torchscript'.")
        device = cfg.model.device if cfg.model.device != "auto" else cfg.eval.device
        imgsz = int(cfg.model.imgsz or cfg.dataset.input_size)
        return TorchscriptClassifier(weights, device=device, imgsz=imgsz)

    if fmt in (ModelFormat.timm, ModelFormat.onnx, ModelFormat.tensorrt):
        raise NotImplementedError(f"Model format '{fmt.value}' is not wired yet in ClassifierRunner.")

    raise ValueError(f"Unsupported model format for classifier: {fmt.value!r}")



# --------------------------------- runner --------------------------------------

class ClassifierRunner(BaseRunner):
    """
    AppConfig-native classification runner.

    Modes:
      (A) Eval-only:
          If cfg.eval.params['predictions_json'] is provided, load predictions and
          compute metrics without running inference.

      (B) Inference:
          Otherwise, build a model by cfg.model.format and run batched inference.

    Outputs:
      - metrics: accuracy / precision / recall / f1 (see compute_prf1_accuracy)
      - artifacts:
          * predictions_json        (per-sample predictions [+ optional probs])
          * runtime_sec             (wall-clock runtime as a string)
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0 = time.time()
        out_dir = _out_dir(cfg)
        preds_path = out_dir / "predictions.json"

        # --------- (A) Eval-only: use precomputed predictions ----------
        pred_json_path = getattr(cfg.eval, "params", {}).get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]

            # after building y_true/y_pred and before returning
            avg = str(cfg.eval.params["average"])  # guaranteed by your defaults.py
            requested = list(cfg.eval.metrics)     # guaranteed by your defaults.py
            # try to extract probs if present in the predictions json
            probs_list = [p.get("probs") for p in preds]
            probs = None
            if probs_list and all(isinstance(pr, list) and len(pr) > 0 for pr in probs_list):
                probs = probs_list  # type: ignore[assignment]

            strict = bool(getattr(cfg.eval, "params", {}).get("metrics_strict", True))
            metrics = compute_metrics_from_config(
                y_true, y_pred, probs=probs, requested=requested, average=avg, strict=strict
            )


            return ensure_runner_result({
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(pred_json_path),
                    "runtime_sec": f"{time.time() - t0:.3f}",
                },
            })

        # --------- (B) Inference ----------
        model = _load_classifier(cfg)
        bs = int(getattr(cfg.eval, "batch_size", 16) or 16)

        y_true: List[int] = []
        y_pred: List[int] = []
        all_preds: List[Dict[str, Any]] = []

        batch: List[Dict[str, Any]] = []
        for sample in _iter_samples(dataset):
            if _is_cancelled(cancel_token):
                break
            batch.append(sample)
            if len(batch) >= bs:
                self._flush_batch(model, batch, y_true, y_pred, all_preds)
                batch.clear()

        if batch and not _is_cancelled(cancel_token):
            self._flush_batch(model, batch, y_true, y_pred, all_preds)

        preds_path.write_text(json.dumps(all_preds, ensure_ascii=False), encoding="utf-8")
        # after preds_path.write_text(...)
        avg = str(cfg.eval.params["average"])
        requested = list(cfg.eval.metrics)
        # extract probs if the model returned them (stored in all_preds)
        probs_list = [p.get("probs") for p in all_preds]
        probs = None
        if probs_list and all(isinstance(pr, list) and len(pr) > 0 for pr in probs_list):
            probs = probs_list  # type: ignore[assignment]

        strict = bool(getattr(cfg.eval, "params", {}).get("metrics_strict", True))
        metrics = compute_metrics_from_config(
            y_true, y_pred, probs=probs, requested=requested, average=avg, strict=strict
        )

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "runtime_sec": f"{time.time() - t0:.3f}",
            },
        })

    # ---------------------------- internal ---------------------------------

    @staticmethod
    def _flush_batch(model: Any, batch: List[Dict[str, Any]],
                     y_true: List[int], y_pred: List[int],
                     out_json: List[Dict[str, Any]]) -> None:
        """
        Run a batch through the model and append results to collectors.

        Model contract:
          - Preferred: predict_batch(paths) -> (preds, probs?)  # probs is optional
          - Fallback:  predict(path) -> int                     # single-file API
        """
        paths = [str(s["path"]) for s in batch]
        labels = [int(s["label"]) for s in batch]

        preds: List[int]
        probs: Optional[List[List[float]]] = None

        if hasattr(model, "predict_batch"):
            out = model.predict_batch(paths)
            if isinstance(out, tuple) and len(out) == 2:
                preds, probs = out  # type: ignore[assignment]
            else:
                preds = list(out)  # type: ignore[assignment]
        else:
            preds = [int(model.predict(p)) for p in paths]  # type: ignore[attr-defined]

        y_true.extend(labels)
        y_pred.extend([int(p) for p in preds])

        # Align probs list length with batch; store None if no probs provided.
        for s, pred, prob in zip(batch, preds, (probs or [[]] * len(batch))):
            out_json.append({
                "id": int(s.get("id", 0)),
                "path": str(s["path"]),
                "label": int(s["label"]),
                "pred": int(pred),
                "probs": (prob if prob else None),
            })