import torch

def test_cls_metrics_dict_compute():
    from core.metrics.classification import ClsMetrics
    m = ClsMetrics(num_classes=3)
    preds = torch.tensor([0, 1, 1, 2])
    targets = torch.tensor([0, 1, 2, 2])
    m.update(preds, targets)
    out = m.compute()
    assert set(out.keys()) == {"accuracy","precision_macro","recall_macro","f1_macro"}
    assert all(isinstance(v, float) for v in out.values())
