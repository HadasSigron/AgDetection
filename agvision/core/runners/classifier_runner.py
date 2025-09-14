# agvision/core/runners/classifier_runner.py
from __future__ import annotations

import json
import time
import importlib.util
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay  # type: ignore

from agvision.core.runners.base import BaseRunner
from agvision.core.config.schema import AppConfig, ModelFormat
from agvision.core.types.runner_result import RunnerResult, ensure_runner_result
from agvision.core.metrics.classification import compute_prf1_accuracy
from agvision.core.eval.reporter import make_run_dir  # creates runs/<task>/<domain>/<bench>/<ts>

# Optional wrappers (if present in your repo)
try:
    from agvision.core.models.torchscript import TorchscriptClassifier  # noqa: F401
except Exception:
    TorchscriptClassifier = None  # type: ignore[misc]

# ------------------------------- helpers --------------------------------------


def _is_cancelled(token: Any | None) -> bool:
    try:
        return bool(token and token.is_set())
    except Exception:
        return bool(token)


def _iter_samples(dataset: Any) -> Iterable[Dict[str, Any]]:
    """
    Normalized access over dataset adapters.
    Expected item keys for classification: {id, path, label}.
    """
    if hasattr(dataset, "iter_samples"):
        return dataset.iter_samples()
    return iter(dataset)


def _out_dir(cfg: AppConfig) -> Path:
    """
    Determine run output directory. Prefer explicit cfg.eval.params['out_dir']
    if provided; otherwise use reporter's convention under cfg.paths.runs_root.
    """
    user_out = cfg.eval.params.get("out_dir") if hasattr(cfg.eval, "params") else None
    if user_out:
        p = Path(str(user_out))
        p.mkdir(parents=True, exist_ok=True)
        return p

    # make_run_dir builds under repo root; we fix the root using cfg.paths.runs_root
    # by joining a relative path produced by make_run_dir.
    rel = Path(make_run_dir("Classification", cfg.domain.value, cfg.benchmark_name))
    # If make_run_dir already wrote absolute, keep it. Otherwise, prefix runs_root.
    return rel if rel.is_absolute() else (cfg.paths.runs_root / rel)


def _dynamic_import(script_path: Path) -> Any:
    """
    Load a Python module by absolute path (no package install required).
    Returns the imported module object.

    The plugin module is expected to expose an entrypoint callable
    (default name: 'build') that returns a model object with:
      - predict_batch(paths: List[str]) -> Tuple[List[int], Optional[List[List[float]]]]
        OR
      - predict(path: str) -> int
    """
    script_path = script_path.resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Script plugin not found: {script_path}")
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec for: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[assignment]
    return module


def _build_classifier_from_script(cfg: AppConfig):
    """
    Build a classifier model from a user-provided script file.
    Lookup order:
      1) cfg.model.extra['script_path'] (absolute or relative to repo root)
      2) models/<cfg.model.name>.py  (repo root)
    Entrypoint name defaults to 'build', can be overridden via cfg.model.extra['entrypoint'].
    """
    extra = dict(cfg.model.extra or {})
    entry_name = str(extra.get("entrypoint", "build"))

    # Resolve path
    if "script_path" in extra and extra["script_path"]:
        script_path = Path(str(extra["script_path"]))
    else:
        # Default convention: repo_root/models/<name>.py
        script_path = Path("models") / f"{cfg.model.name}.py"

    module = _dynamic_import(script_path)
    if not hasattr(module, entry_name):
        raise AttributeError(
            f"Entrypoint '{entry_name}' not found in {script_path}. "
            f"Provide a callable that returns a classifier object."
        )
    builder = getattr(module, entry_name)
    # Pass cfg to the builder so plugins can read cfg.model/imgsz/device/num_classes/etc.
    return builder(cfg)


def _load_classifier(cfg: AppConfig):
    """
    Build/Load a classifier according to cfg.model.format.
    Supports:
      - script       (dynamic plugin)
      - torchscript  (via TorchscriptClassifier wrapper, if available)
      - timm/onnx/...: add wrappers as needed or raise NotImplementedError
    """
    m = cfg.model
    fmt = m.format

    if fmt == ModelFormat.script:
        return _build_classifier_from_script(cfg)

    if fmt == ModelFormat.torchscript:
        if TorchscriptClassifier is None:
            raise RuntimeError("TorchscriptClassifier wrapper is not available in this build.")
        weights = (m.weights or "").as_posix()
        if not weights:
            raise ValueError("cfg.model.weights is required for format='torchscript'.")
        device = m.device if m.device != "auto" else cfg.eval.device
        imgsz = int(m.imgsz or cfg.dataset.input_size)
        return TorchscriptClassifier(weights, device=device, imgsz=imgsz)

    # Placeholders for additional formats you may add later
    if fmt in (ModelFormat.timm, ModelFormat.onnx, ModelFormat.tensorrt):
        raise NotImplementedError(f"Model format '{fmt.value}' is not wired yet in ClassifierRunner.")

    # Fallback for unknown
    raise ValueError(f"Unsupported model format for classifier: {fmt.value!r}")


def _plot_conf_mat(y_true: List[int], y_pred: List[int], class_names: List[str], out_path: Path) -> None:
    if not y_true:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, xticks_rotation=45, colorbar=False
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _class_names(dataset: Any, preds_json: List[Dict[str, Any]]) -> List[str]:
    if hasattr(dataset, "class_names"):
        return list(dataset.class_names())
    # Infer max class id from predictions/labels
    m = 0
    for p in preds_json:
        m = max(m, int(p.get("label", 0)), int(p.get("pred", 0)))
    return [str(i) for i in range(m + 1)]

# --------------------------------- runner --------------------------------------


class ClassifierRunner(BaseRunner):
    """
    AppConfig-native classifier runner.

    Modes:
      (A) Eval-only: if cfg.eval.params['predictions_json'] is provided, load it and compute metrics.
      (B) Inference: otherwise, build a model according to cfg.model.format and run batched inference.

    Output:
      - metrics: numeric-only (e.g., accuracy / precision / recall / f1)
      - artifacts: predictions_json + confusion_matrix_png + (optional) runtime_sec
    """

    def run(self, dataset: Any, cfg: AppConfig, cancel_token: Any | None = None) -> RunnerResult:
        t0 = time.time()
        out_dir = _out_dir(cfg)
        preds_path = out_dir / "predictions.json"
        cm_path = out_dir / "confusion_matrix.png"

        # --------- (A) Eval-only (load precomputed predictions) ----------
        pred_json_path = cfg.eval.params.get("predictions_json")
        if pred_json_path:
            preds = json.loads(Path(str(pred_json_path)).read_text(encoding="utf-8"))
            y_true = [int(p["label"]) for p in preds]
            y_pred = [int(p["pred"]) for p in preds]
            class_names = _class_names(dataset, preds)

            avg = str(cfg.eval.params.get("average", "macro"))
            metrics = compute_prf1_accuracy(y_true, y_pred, average=avg)
            _plot_conf_mat(y_true, y_pred, class_names, cm_path)

            return ensure_runner_result({
                "metrics": metrics,
                "artifacts": {
                    "predictions_json": str(pred_json_path),
                    "confusion_matrix_png": str(cm_path),
                    "runtime_sec": f"{time.time()-t0:.3f}",
                },
            })

        # --------- (B) Inference ----------
        model = _load_classifier(cfg)
        bs = int(cfg.eval.batch_size or 16)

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

        class_names = _class_names(dataset, all_preds)
        avg = str(cfg.eval.params.get("average", "macro"))
        metrics = compute_prf1_accuracy(y_true, y_pred, average=avg)
        _plot_conf_mat(y_true, y_pred, class_names, cm_path)

        return ensure_runner_result({
            "metrics": metrics,
            "artifacts": {
                "predictions_json": str(preds_path),
                "confusion_matrix_png": str(cm_path),
                "runtime_sec": f"{time.time()-t0:.3f}",
            },
        })

    # ---------------------------- internal ---------------------------------

    @staticmethod
    def _flush_batch(model: Any, batch: List[Dict[str, Any]],
                     y_true: List[int], y_pred: List[int],
                     out_json: List[Dict[str, Any]]) -> None:
        """
        Run a batch through the model and append to collectors.

        Model contract:
          - Prefer predict_batch(paths) -> (preds: List[int], probs?: List[List[float]])
          - Fallback: predict(path) -> int (no probs)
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

        for s, pred, prob in zip(batch, preds, (probs or [[]] * len(batch))):
            out_json.append({
                "id": int(s.get("id", 0)),
                "path": str(s["path"]),
                "label": int(s["label"]),
                "pred": int(pred),
                "probs": (prob if prob else None),
            })
