import numpy as np

def as_bool(a: np.ndarray) -> np.ndarray:
    return a.astype(bool)

def binary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = as_bool(pred_mask); g = as_bool(gt_mask)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    return float(inter) / float(union) if union else 1.0

def confusion_counts(pred_mask: np.ndarray, gt_mask: np.ndarray):
    p = as_bool(pred_mask); g = as_bool(gt_mask)
    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum()
    tn = np.logical_and(~p, ~g).sum()
    return int(tp), int(fp), int(fn), int(tn)

def precision_recall_f1(tp: int, fp: int, fn: int):
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(prec), float(rec), float(f1)

def dice_from_counts(tp: int, fp: int, fn: int):
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0

def pixel_accuracy(tp: int, tn: int, fp: int, fn: int):
    total = tp + tn + fp + fn
    return float((tp + tn) / total) if total > 0 else 0.0
