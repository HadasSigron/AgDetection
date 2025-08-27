import torch
import pytest

def _toy_preds_targets():
    # preds: 0,1,1,2 ; targets: 0,1,2,2  (accuracy=0.75)
    preds = torch.tensor([0, 1, 1, 2])
    targets = torch.tensor([0, 1, 2, 2])
    return preds, targets

@pytest.mark.parametrize("name", ["accuracy","precision_macro","recall_macro","f1_macro"])
def test_single_metric_variants(name):
    from core.metrics.single_metric import build_single_metric
    m = build_single_metric(name, num_classes=3)
    preds, targets = _toy_preds_targets()
    m.update(preds, targets)
    value, out = m.compute()
    assert isinstance(value, float)
    assert name in out and isinstance(out[name], float)

def test_single_metric_unsupported_raises():
    from core.metrics.single_metric import build_single_metric, _SingleMetric
    with pytest.raises(ValueError):
        _SingleMetric("not_a_metric", num_classes=3)
