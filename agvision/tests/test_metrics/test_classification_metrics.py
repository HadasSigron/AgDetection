"""
Unit tests for classification metrics utility: compute_metrics_from_config.

Focus:
  - strict behavior (top-k without probs ⇒ error, unknown metrics ⇒ error when strict=True)
  - non-strict behavior ignores unknown metrics
  - top-k with valid probs
  - AUROC OvR/OvO with multiclass probs
"""

from __future__ import annotations
import math
import numpy as np
import pytest

from agvision.core.metrics.classification import compute_metrics_from_config


def test_topk_without_probs_raises_in_strict_mode():
    """Requesting 'top5' without probabilities must raise KeyError when strict=True."""
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    with pytest.raises(KeyError):
        compute_metrics_from_config(
            y_true, y_pred,
            requested=["accuracy", "top5"],
            average="macro",
            strict=True,
            probs=None,
        )


def test_unknown_metric_is_ignored_when_non_strict():
    """Unknown metric names are skipped when strict=False."""
    y_true = [0, 1, 2, 2]
    y_pred = [0, 1, 1, 2]
    out = compute_metrics_from_config(
        y_true, y_pred,
        requested=["accuracy", "foo_bar_unknown"],
        average="macro",
        strict=False,
        probs=None,
    )
    assert "accuracy" in out and isinstance(out["accuracy"], float)
    assert "foo_bar_unknown" not in out


def test_strict_unknown_metric_raises():
    """In strict=True, requesting an unknown metric must raise KeyError."""
    y_true = [0, 1, 1]
    y_pred = [0, 1, 0]
    with pytest.raises(KeyError):
        compute_metrics_from_config(
            y_true, y_pred,
            requested=["accuracy", "does_not_exist"],
            average="macro",
            strict=True,
        )


def test_topk_and_base_metrics_ok_with_probs():
    """With valid probability vectors, topK metrics should compute and be >= top1."""
    y_true = [0, 1, 2, 1]
    probs = [
        [0.6, 0.3, 0.1],  # true=0
        [0.2, 0.7, 0.1],  # true=1
        [0.2, 0.3, 0.5],  # true=2
        [0.4, 0.5, 0.1],  # true=1
    ]
    y_pred = [int(np.argmax(p)) for p in probs]
    out = compute_metrics_from_config(
        y_true, y_pred,
        requested=["accuracy", "precision", "recall", "f1", "top1", "top2"],
        average="macro",
        strict=True,
        probs=probs,
    )
    assert set(out) == {"accuracy", "precision", "recall", "f1", "top1", "top2"}
    assert out["top2"] >= out["top1"]
    assert 0.0 <= out["top1"] <= 1.0
    assert 0.0 <= out["top2"] <= 1.0


def test_auroc_multiclass_ovr_ovo():
    """AUROC (OvR and OvO) should compute for multiclass probs in [0,1]."""
    y_true = [0, 1, 2, 1, 0, 2]
    probs = [
        [0.8, 0.1, 0.1],
        [0.2, 0.5, 0.3],
        [0.3, 0.2, 0.5],
        [0.1, 0.7, 0.2],
        [0.6, 0.3, 0.1],
        [0.2, 0.1, 0.7],
    ]
    y_pred = [int(np.argmax(p)) for p in probs]
    out = compute_metrics_from_config(
        y_true, y_pred,
        requested=["auroc_ovr", "auroc_ovo"],
        average="macro",
        strict=True,
        probs=probs,
    )
    assert "auroc_ovr" in out and "auroc_ovo" in out
    assert 0.0 <= out["auroc_ovr"] <= 1.0 and not math.isnan(out["auroc_ovr"])
    assert 0.0 <= out["auroc_ovo"] <= 1.0 and not math.isnan(out["auroc_ovo"])
