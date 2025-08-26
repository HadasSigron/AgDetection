from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from core.persistence.store import ResultStore

def test_store_upsert_and_summary(tmp_path: Path):
    # Arrange
    db = tmp_path / "results.sqlite"
    store = ResultStore(db)
    key = SimpleNamespace(path="X.png", mtime=123.0, size=3)
    # Act
    store.upsert_sample(run_id="run1", key=key, pred_class=1, prob=0.75)
    store.save_summary(run_id="run1",
                       meta={"dataset_root": "/root", "model_name": "resnet18"},
                       metrics={"accuracy": 0.5})
    # Assert
    assert db.exists() and db.stat().st_size > 0
