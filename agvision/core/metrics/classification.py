"""Classification metrics (placeholder)."""


from __future__ import annotations
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np


def _per_class_counts(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute TP/FP/FN per class for multi-class classification.

    Args:
        y_true: Ground-truth labels, shape (N,)
        y_pred: Predicted labels, shape (N,)
        classes: Unique class ids, shape (C,)

    Returns:
        tp: True positives per class, shape (C,)
        fp: False positives per class, shape (C,)
        fn: False negatives per class, shape (C,)
    """
    C = classes.shape[0]
    tp = np.zeros(C, dtype=np.int64)
    fp = np.zeros(C, dtype=np.int64)
    fn = np.zeros(C, dtype=np.int64)

    for i, c in enumerate(classes):
        tp[i] = int(((y_pred == c) & (y_true == c)).sum())
        fp[i] = int(((y_pred == c) & (y_true != c)).sum())
        fn[i] = int(((y_pred != c) & (y_true == c)).sum())
    return tp, fp, fn


def _safe_div(a: np.ndarray, b: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """
    Element-wise safe division with zero-division handling.
    """
    out = np.full_like(a, fill, dtype=np.float64)
    mask = b != 0
    out[mask] = a[mask] / b[mask]
    return out


def compute_prf1_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    average: str = "macro",
) -> Dict[str, float]:
    """
    Compute Accuracy, Precision, Recall, and F1 for multi-class classification
    without external dependencies (sklearn-agnostic).

    Args:
        y_true: Ground-truth labels
        y_pred: Predicted labels
        average: One of {"macro", "micro", "weighted"}.

    Returns:
        {
          "accuracy": float,
          "precision": float,
          "recall": float,
          "f1": float
        }
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    if yt.size == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    classes = np.unique(np.concatenate([yt, yp], axis=0))
    C = classes.shape[0]
    acc = float((yt == yp).mean())

    # Per-class counts
    tp, fp, fn = _per_class_counts(yt, yp, classes)
    precision_c = _safe_div(tp, tp + fp, fill=0.0)
    recall_c    = _safe_div(tp, tp + fn, fill=0.0)
    f1_c_num    = 2.0 * precision_c * recall_c
    f1_c_den    = precision_c + recall_c
    f1_c        = _safe_div(f1_c_num, f1_c_den, fill=0.0)

    supports = np.array([(yt == c).sum() for c in classes], dtype=np.int64)
    total_support = int(supports.sum()) if supports.size > 0 else 0

    if average == "micro":
        # Micro-averaging: aggregate counts first, then compute metrics
        TP = int(tp.sum())
        FP = int(fp.sum())
        FN = int(fn.sum())
        prec = float(TP / (TP + FP)) if (TP + FP) > 0 else 0.0
        rec  = float(TP / (TP + FN)) if (TP + FN) > 0 else 0.0
        f1   = float(0.0 if (prec + rec) == 0.0 else (2 * prec * rec) / (prec + rec))
    elif average == "weighted" and total_support > 0:
        w = supports / total_support
        prec = float((w * precision_c).sum())
        rec  = float((w * recall_c).sum())
        f1   = float((w * f1_c).sum())
    else:
        # default macro (simple mean)
        prec = float(precision_c.mean()) if C > 0 else 0.0
        rec  = float(recall_c.mean())    if C > 0 else 0.0
        f1   = float(f1_c.mean())        if C > 0 else 0.0

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
