from pathlib import Path

# Reuse tiny fakes from eval_worker test
import torch

class _FakeDataset:
    def __init__(self): self.class_to_idx={"a":0,"b":1}
    def __len__(self): return 4

class _FakeLoader:
    def __init__(self): self.dataset=_FakeDataset()
    def __iter__(self):
        x = torch.randn(2,3,8,8); y = torch.tensor([0,1]); p = ["p1","p2"]
        yield x,y,p
        yield x,y,p

class _FakeModel:
    def predict(self, batch):
        b = batch.shape[0]
        probs = torch.zeros(b, 2, dtype=torch.float32); probs[:,0]=1.0
        preds = probs.argmax(dim=1)
        return preds, probs

class _AggSingle:
    def __init__(self, num_classes): self.c=0; self.t=0
    def update(self, preds, targets): self.c += (preds==targets).sum().item(); self.t += preds.numel()
    def compute(self): 
        acc=float(self.c/max(1,self.t)); return acc, {"accuracy":acc}

def test_sweep_worker_csv(tmp_path):
    from workers.sweep_worker import SweepWorker
    cfgs = [{"model_name":"m1","input_size":224,"tta_level":"off","metric":"accuracy"},
            {"model_name":"m2","input_size":320,"tta_level":"standard","metric":"accuracy"}]

    w = SweepWorker(
        make_loader=lambda size: (_FakeLoader(), 2),
        make_model=lambda n, m, t: _FakeModel(),
        make_metrics=lambda n, name: _AggSingle(n),
        resource_sampler=lambda: type("R",(),{"cpu_percent":10.,"ram_percent":20.})(),
        stop_flag=lambda: False,
        reports_root=tmp_path,
        configs=cfgs,
    )
    out = {}
    w.signals.done.connect(lambda m: out.setdefault("m", m))
    w.run()
    m = out["m"]
    csv_path = Path(m["csv"])
    assert csv_path.exists()
    # file should have header + 2 lines
    text = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(text) >= 3
