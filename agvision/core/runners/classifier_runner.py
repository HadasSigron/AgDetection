# core/runners/classifier_runner.py
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

# Project-local utilities (existing in your tree)
from core.models.timm_classifier import TimmClassifier
from core.metrics.classification import ClsMetrics
from core.reporting.reporter import Reporter


# ──────────────────────────────────────────────────────────────────────────────
# Data structures & small helpers
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _PredRow:
    """
    One prediction record to persist into predictions.json.

    Attributes:
        path: Original image path (string as provided by the dataset).
        target_idx: Ground-truth class index.
        target_label: Human-readable ground-truth class label.
        pred_idx: Predicted class index (argmax on probabilities).
        pred_label: Human-readable predicted class label.
        prob: Max probability for the predicted class in [0, 1].
    """
    path: str
    target_idx: int
    target_label: str
    pred_idx: int
    pred_label: str
    prob: float


def _is_cancelled(token: Any) -> bool:
    """
    Robust cancellation check.

    Supported token shapes:
      • None → never cancelled
      • Callable → cancelled when it returns True
      • Event-like → has is_set()/isSet()
      • Object with boolean attribute (e.g., .cancelled / .canceled / .stopped)

    Returns:
        True if cancellation was requested; False otherwise.
    """
    if token is None:
        return False

    try:
        if callable(token):
            return bool(token())
    except Exception:
        pass

    for attr in ("is_set", "isSet", "is_cancellation_requested", "is_cancelled"):
        if hasattr(token, attr):
            try:
                return bool(getattr(token, attr)())
            except Exception:
                pass

    for attr in ("cancelled", "canceled", "stop", "stopped"):
        if hasattr(token, attr):
            try:
                return bool(getattr(token, attr))
            except Exception:
                pass

    return False


def _ensure_loader(
    dataset_or_loader: Dataset | DataLoader,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    """
    Normalize the input into a torch DataLoader (no shuffling).

    Expected dataset item shape: (image_tensor, target_idx, path_str)

    Args:
        dataset_or_loader: A Dataset instance or a ready DataLoader.
        batch_size: Loader batch size if we need to build one.
        num_workers: Loader workers if we need to build one.

    Returns:
        A DataLoader that yields (images, targets, paths).
    """
    if isinstance(dataset_or_loader, DataLoader):
        return dataset_or_loader

    pin = torch.cuda.is_available()
    return DataLoader(
        dataset_or_loader,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )


def _idx_to_class(dataset: Any) -> Dict[int, str]:
    """
    Build index→label mapping from a dataset.

    Resolution order:
        1) dataset.class_to_idx (dict[str,int]) → invert
        2) dataset.classes (list[str])
        3) dataset.class_names (list[str])

    Raises:
        ValueError: if labels cannot be inferred.
    """
    if hasattr(dataset, "class_to_idx") and isinstance(dataset.class_to_idx, Mapping):
        return {v: k for k, v in dataset.class_to_idx.items()}

    if hasattr(dataset, "classes"):
        return {i: str(name) for i, name in enumerate(getattr(dataset, "classes"))}

    if hasattr(dataset, "class_names"):
        return {i: str(name) for i, name in enumerate(getattr(dataset, "class_names"))}

    raise ValueError(
        "Cannot infer class names. Provide dataset.class_to_idx or .classes/.class_names."
    )


def _load_existing_rows(pred_json_path: Path) -> List[_PredRow]:
    """
    Load previously saved predictions for resume.

    Supports two formats (both accepted):
      • JSON array: [ {...}, {...}, ... ]
      • JSONL: one JSON object per line

    Returns:
        A list of _PredRow loaded from file, or an empty list if none.
    """
    if not pred_json_path.exists():
        return []

    text = pred_json_path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    rows: List[_PredRow] = []
    # Try array-form first
    try:
        data = json.loads(text)
        if isinstance(data, list):
            for d in data:
                rows.append(_PredRow(**d))
            return rows
    except Exception:
        pass

    # Fallback: JSONL
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(_PredRow(**json.loads(line)))
    return rows


def _dump_rows_json(path: Path, rows: Iterable[_PredRow]) -> None:
    """
    Save rows as a pretty JSON array (compact & stable for diffing).
    Overwrites the file.
    """
    arr = [asdict(r) for r in rows]
    path.write_text(json.dumps(arr, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# Main runner
# ──────────────────────────────────────────────────────────────────────────────

class ClassifierRunner:
    """
    Shared Runner for evaluating image classification models.

    Contract:
        metrics, artifacts = ClassifierRunner().run(dataset_or_loader, config, cancel_token)

    It computes accuracy, macro-precision, macro-recall, and macro-F1
    (via core.metrics.classification.ClsMetrics), and produces artifacts:
        • predictions.json  – per-sample rows with path/true/pred/prob
        • confusion_matrix.png
        • metrics.json

    It supports cancel/resume:
        • Checks `cancel_token` each batch and stops gracefully.
        • If `config['resume']=True` and predictions.json exists (for the same run_id),
          it loads previous rows and seeds the metric accumulators accordingly,
          then skips already processed sample paths.
    """

    def run(
        self,
        dataset_or_loader: Dataset | DataLoader,
        config: Dict[str, Any],
        cancel_token: Any = None,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        """
        Execute the evaluation.

        Args:
            dataset_or_loader:
                A dataset adapter or a ready DataLoader.
                Each item must be a triple: (image_tensor, target_idx, path_str).
            config:
                {
                  # Model
                  "model": Optional[object with .predict(batch)->(preds, probs)],
                  "model_name": Optional[str],   # e.g., "resnet18" (used if model not supplied)
                  "device": Optional[str],       # "cuda" | "cpu"

                  # Batching
                  "batch_size": int = 16,
                  "num_workers": int = 0,

                  # Output
                  "out_dir": str|Path = "reports",
                  "run_id": Optional[str],
                  "resume": bool = False,
                }
            cancel_token:
                None, a callable returning bool, an Event-like object with is_set(),
                or an object with boolean flags (e.g., .cancelled).

        Returns:
            metrics: Dict[str, float]
                {
                  "accuracy": ...,
                  "precision_macro": ...,
                  "recall_macro": ...,
                  "f1_macro": ...,
                  "seen": <int>,       # evaluated samples
                  "total": <int>,      # dataset length
                  "stopped": <bool>,   # True if cancelled mid-run
                  "run_id": "<uuid or provided id>",
                }

            artifacts: Dict[str, str]
                {
                  "run_id": "<id>",
                  "predictions_json": "<path>",
                  "confusion_matrix_png": "<path>",
                  "metrics_json": "<path>",
                }
        """
        # ── 1) Normalize configuration & IO paths ─────────────────────────────
        batch_size = int(config.get("batch_size", 16))
        num_workers = int(config.get("num_workers", 0))
        out_dir = Path(config.get("out_dir", "reports"))
        out_dir.mkdir(parents=True, exist_ok=True)

        run_id = str(config.get("run_id") or uuid.uuid4())
        resume = bool(config.get("resume", False))

        loader = _ensure_loader(dataset_or_loader, batch_size, num_workers)
        ds = loader.dataset  # type: ignore[assignment]

        idx2class = _idx_to_class(ds)
        num_classes = len(idx2class)
        total_items = len(ds)

        # ── 2) Build or use the model ─────────────────────────────────────────
        model = config.get("model")
        if model is None:
            model_name = config.get("model_name", "resnet18")
            model = TimmClassifier(
                model_name=model_name,
                num_classes=num_classes,
                device=config.get("device"),
            )

        # ── 3) Prepare reporter & artifact file paths ─────────────────────────
        reporter = Reporter(out_dir)
        preds_path = out_dir / f"{run_id}_predictions.json"
        metrics_path = out_dir / f"{run_id}_metrics.json"
        confmat_path = out_dir / f"{run_id}_confusion.png"

        # ── 4) Resume state (if requested) ────────────────────────────────────
        rows: List[_PredRow] = []
        processed_paths: set[str] = set()

        metrics = ClsMetrics(num_classes=num_classes)
        y_true: List[int] = []
        y_pred: List[int] = []

        if resume and preds_path.exists():
            prior = _load_existing_rows(preds_path)
            if prior:
                rows.extend(prior)
                processed_paths = {r.path for r in prior}

                # Seed accumulators so final metrics include previous progress.
                prev_t = torch.tensor([r.target_idx for r in prior], dtype=torch.long)
                prev_p = torch.tensor([r.pred_idx for r in prior], dtype=torch.long)
                metrics.update(prev_p, prev_t)
                y_true.extend(prev_t.tolist())
                y_pred.extend(prev_p.tolist())

        # ── 5) Main evaluation loop ───────────────────────────────────────────
        stopped = False

        for batch, targets, paths in loader:
            # Respect cancellation as soon as possible
            if _is_cancelled(cancel_token):
                stopped = True
                break

            # Skip items already processed (resume)
            keep_idx = [i for i, p in enumerate(paths) if p not in processed_paths]
            if not keep_idx:
                continue

            # Narrow the batch to the unprocessed indices
            keep_idx_tensor = torch.tensor(keep_idx, dtype=torch.long)
            bx = batch.index_select(0, keep_idx_tensor)
            ty = targets.index_select(0, keep_idx_tensor)
            pp = [paths[i] for i in keep_idx]

            # Inference: model must return (pred_indices[B], probs[B, C])
            pred_idx_tensor, probs_tensor = model.predict(bx)

            # Update metrics accumulators
            metrics.update(pred_idx_tensor, ty)

            # Collect for confusion matrix and artifacts
            y_true.extend(ty.tolist())
            y_pred.extend(pred_idx_tensor.tolist())

            # Serialize one row per sample
            for i, pth in enumerate(pp):
                ti = int(ty[i])
                pi = int(pred_idx_tensor[i])
                row = _PredRow(
                    path=str(pth),
                    target_idx=ti,
                    target_label=idx2class.get(ti, str(ti)),
                    pred_idx=pi,
                    pred_label=idx2class.get(pi, str(pi)),
                    prob=float(probs_tensor[i].max().item()),
                )
                rows.append(row)
                processed_paths.add(row.path)

        # ── 6) Final metrics computation (robust to empty) ────────────────────
        if len(y_true) == 0:
            metrics_dict = {
                "accuracy": 0.0,
                "precision_macro": 0.0,
                "recall_macro": 0.0,
                "f1_macro": 0.0,
            }
            seen = 0
        else:
            metrics_dict = metrics.compute()
            seen = len(y_true)

        metrics_dict = {
            **metrics_dict,
            "seen": int(seen),
            "total": int(total_items),
            "stopped": bool(stopped),
            "run_id": run_id,
        }

        # ── 7) Persist artifacts ──────────────────────────────────────────────
        _dump_rows_json(preds_path, rows)  # predictions.json
        reporter.save_metrics(run_id, metrics_dict)  # metrics.json
        reporter.save_confmat(
            run_id,
            y_true,
            y_pred,
            [idx2class[i] for i in range(num_classes)],
        )  # confusion_matrix.png

        artifacts = {
            "run_id": run_id,
            "predictions_json": str(preds_path),
            "confusion_matrix_png": str(confmat_path),
            "metrics_json": str(metrics_path),
        }
        return metrics_dict, artifacts
