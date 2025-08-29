import numpy as np
import pytest
import metrics

def test_binary_iou_perfect_match():
    gt = np.zeros((10, 10), dtype=bool); gt[2:8, 2:8] = True
    pred = gt.copy()
    iou = metrics.binary_iou(pred, gt)
    assert iou == pytest.approx(1.0)

def test_binary_iou_no_overlap():
    gt = np.zeros((10, 10), dtype=bool); gt[0:4, 0:4] = True
    pred = np.zeros((10, 10), dtype=bool); pred[6:9, 6:9] = True
    iou = metrics.binary_iou(pred, gt)
    assert iou == pytest.approx(0.0)

def test_binary_iou_partial_overlap():
    # GT area = 4, Pred area = 4, overlap = 2 => IoU = 2/(4+4-2) = 2/6
    gt = np.zeros((5, 5), dtype=bool)
    pred = np.zeros((5, 5), dtype=bool)
    gt[1:3, 1:3] = True
    pred[2:4, 1:3] = True
    iou = metrics.binary_iou(pred, gt)
    assert iou == pytest.approx(2/6, rel=1e-6)

def test_binary_iou_empty_union_is_one():
    gt = np.zeros((3, 3), dtype=bool)
    pred = np.zeros((3, 3), dtype=bool)
    iou = metrics.binary_iou(pred, gt)
    assert iou == pytest.approx(1.0)

def test_confusion_and_prf1_and_dice_and_acc_edges():
    from metrics import confusion_counts, precision_recall_f1, dice_from_counts, pixel_accuracy

    # Case: all background
    gt = np.zeros((4,4), dtype=bool)
    pred = np.zeros((4,4), dtype=bool)
    tp, fp, fn, tn = confusion_counts(pred, gt)
    assert (tp, fp, fn, tn) == (0,0,0,16)

    p, r, f1 = precision_recall_f1(tp, fp, fn)
    assert (p, r, f1) == (0.0, 0.0, 0.0)

    dice = dice_from_counts(tp, fp, fn)
    assert dice == 0.0

    acc = pixel_accuracy(tp, tn, fp, fn)
    assert acc == 1.0

    # Case: perfect positives
    gt[:] = True; pred[:] = True
    tp, fp, fn, tn = confusion_counts(pred, gt)
    assert (tp, fp, fn, tn) == (16,0,0,0)
    p, r, f1 = precision_recall_f1(tp, fp, fn)
    assert (p, r, f1) == (1.0, 1.0, 1.0)
    dice = dice_from_counts(tp, fp, fn)
    assert dice == 1.0
    acc = pixel_accuracy(tp, tn, fp, fn)
    assert acc == 1.0
