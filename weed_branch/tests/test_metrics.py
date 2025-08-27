import numpy as np
import pytest
import metrics

def test_binary_iou_perfect_match():
    gt = np.zeros((10, 10), dtype=bool)
    gt[2:8, 2:8] = True
    pred = gt.copy()
    iou = metrics.binary_iou(pred, gt)
    assert iou == pytest.approx(1.0)

def test_binary_iou_no_overlap():
    gt = np.zeros((10, 10), dtype=bool)
    gt[0:4, 0:4] = True
    pred = np.zeros((10, 10), dtype=bool)
    pred[6:9, 6:9] = True
    iou = metrics.binary_iou(pred, gt)
    assert iou == pytest.approx(0.0)

def test_binary_iou_partial_overlap():
    # GT שטח=4, Pred שטח=4, חפיפה=2 => IoU = 2/(4+4-2)=2/6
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
